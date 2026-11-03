"""Fixed inference entry point; subprocess isolates model lifetime from HTTP worker."""
import sys
import torch
from totalsegmentator.python_api import totalsegmentator
from totalsegmentator.config import setup_totalseg, set_config_key

def main():
    source, output, task = sys.argv[1:]
    if task not in {'total_mr','liver_lesions_mr'}:
        raise ValueError('unsupported_task')
    setup_totalseg()
    set_config_key('send_usage_stats', False)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.15)
    totalsegmentator(source, output, task=task,
        roi_subset=['liver'] if task == 'total_mr' else None,
        device='gpu', nr_thr_resamp=2, nr_thr_saving=1, quiet=True)

if __name__ == '__main__':
    main()
