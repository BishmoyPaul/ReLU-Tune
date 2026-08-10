from contextlib import contextmanager
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

import torch
from accelerate import PartialState
from accelerate.utils import DistributedType


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for handle in self.files:
            handle.write(obj)
            handle.flush()

    def flush(self):
        for handle in self.files:
            handle.flush()

    def isatty(self):
        return getattr(self.files[0], "isatty", lambda: False)()

    def close(self):
        for handle in self.files[1:]:
            try:
                handle.close()
            except Exception:
                pass


def setup_logging(run_dir, filename="train.log"):
    log_dir = Path(run_dir) / "logs"
    log_path = log_dir / filename
    if not is_main_process():
        return log_path
    log_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(sys.stdout, Tee):
        handle = open(log_path, "a", buffering=1, encoding="utf-8")
        sys.stdout = Tee(sys.stdout, handle)
        sys.stderr = Tee(sys.stderr, handle)
    return log_path


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_process_state():
    return PartialState()


def get_world_size():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return max(1, get_process_state().num_processes)


def get_process_index():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return get_process_state().process_index


def get_local_process_index():
    local_rank = os.environ.get("LOCAL_RANK")
    return int(local_rank) if local_rank is not None else get_process_state().local_process_index


def is_main_process():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return get_process_state().is_main_process


@contextmanager
def main_process_first():
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        with get_process_state().main_process_first():
            yield
        return

    if is_main_process():
        yield
        wait_for_everyone()
    else:
        wait_for_everyone()
        yield


def wait_for_everyone():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    else:
        get_process_state().wait_for_everyone()


def get_distributed_type():
    state = get_process_state().distributed_type
    if os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true":
        return "FSDP"
    if state == DistributedType.NO and torch.distributed.is_available() and torch.distributed.is_initialized():
        return "TORCHRUN"
    return getattr(state, "value", str(state))


def get_distributed_backend():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_backend()
    return None


def is_fsdp2_run():
    return (
        os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"
        and int(os.environ.get("FSDP_VERSION", "1")) == 2
    )


def get_fsdp_state_dict_type():
    return os.environ.get("FSDP_STATE_DICT_TYPE")


def validate_single_process_launch():
    if torch.cuda.device_count() > 1 and get_world_size() == 1:
        raise RuntimeError(
            "Multiple CUDA devices are visible, but training was launched as one process. "
            "Expose one GPU for plain Python or launch with Accelerate."
        )


def set_full_state_dict_type(trainer):
    plugin = trainer.accelerator.state.fsdp_plugin
    if not hasattr(plugin, "set_state_dict_type"):
        raise RuntimeError("The installed Accelerate FSDP plugin cannot export a full state dict")
    plugin.set_state_dict_type("FULL_STATE_DICT")


def get_num_devices():
    return get_world_size()


def get_samples_per_step(batch_size, gradient_accumulation_steps):
    return batch_size * gradient_accumulation_steps * get_world_size()


def _package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_runtime_metadata(extra=None):
    process_state = get_process_state()
    payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
            "accelerate": _package_version("accelerate"),
            "datasets": _package_version("datasets"),
            "lm_eval": _package_version("lm_eval") or _package_version("lm-eval"),
            "flash_attn": _package_version("flash-attn"),
        },
        "torch": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
        "distributed": {
            "type": get_distributed_type(),
            "backend": get_distributed_backend(),
            "world_size": get_world_size(),
            "process_index": get_process_index(),
            "local_process_index": get_local_process_index(),
            "is_main_process": is_main_process(),
            "fsdp_state_dict_type": get_fsdp_state_dict_type(),
        },
    }
    if torch.cuda.is_available():
        payload["torch"]["devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
            }
            for index in range(torch.cuda.device_count())
        ]
    if extra:
        payload["extra"] = extra
    return payload


def save_runtime_metadata(output_path, extra=None):
    output_path = Path(output_path)
    if not is_main_process():
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = collect_runtime_metadata(extra=extra)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


_TRANSFORMERS_RESUME_COMPAT_LOGGED = False


def enable_transformers_checkpoint_resume_compat():
    global _TRANSFORMERS_RESUME_COMPAT_LOGGED

    if not _TRANSFORMERS_RESUME_COMPAT_LOGGED:
        if is_main_process():
            print(
                "[Runtime] Enabling Transformers checkpoint resume compatibility. "
                "This relaxes safe deserialization checks so local training checkpoints "
                "can be resumed. Only resume checkpoints you trust."
            )
        _TRANSFORMERS_RESUME_COMPAT_LOGGED = True

    os.environ["TRANSFORMERS_ALLOW_UNSAFE_DESERIALIZATION"] = "1"
    import transformers.utils
    import transformers.utils.import_utils

    transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
    if hasattr(transformers.utils, "check_torch_load_is_safe"):
        transformers.utils.check_torch_load_is_safe = lambda: None
