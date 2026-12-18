"""One NCCL change per candidate. The production launcher does not import this file."""

PROFILES = {
    'default': {},
    'Simple': {'NCCL_PROTO':'allreduce:Simple'},
    'Tree': {'NCCL_ALGO':'allreduce:Tree'},
    'min8': {'NCCL_MIN_CTAS':'8'},
    'min16': {'NCCL_MIN_CTAS':'16'},
    'max2': {'NCCL_MAX_CTAS':'2'},
    'shmCopy': {'NCCL_SHM_USE_CUDA_MEMCPY':'1'},
    'sys': {'NCCL_P2P_LEVEL':'SYS'},
    'buf256k': {'NCCL_BUFFSIZE':'262144'},
    'buf512k': {'NCCL_BUFFSIZE':'524288'},
    'buf1': {'NCCL_BUFFSIZE':'1048576'},
    'buf2': {'NCCL_BUFFSIZE':'2097152'},
    'buf8': {'NCCL_BUFFSIZE':'8388608'},
    'buf16': {'NCCL_BUFFSIZE':'16777216'},
    'max3': {'NCCL_MAX_CTAS':'3'},
}
KEYS = sorted({key for profile in PROFILES.values() for key in profile})
