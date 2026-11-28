import os
import subprocess
import sys
import time

from utils import get_ram_used_gb

RAM_LIMIT_GB = 11.5


def make_cpu_env() -> dict:
    """Return environment with strict 10-thread OpenMP/BLAS caps for thermal & RAM safety."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "10"
    env["MKL_NUM_THREADS"] = "10"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "10"
    return env


def run_sequential(cmd_args: list[str], label: str, env: dict) -> None:
    """Run a single command sequentially with unbuffered streaming output."""
    print(f"\n>>> [SEQ START] {label} | RAM used={get_ram_used_gb():.2f} GB", flush=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-u"] + cmd_args, env=env, check=True)
    print(f"<<< [SEQ DONE]  {label} | exit={proc.returncode} | {time.time()-t0:.1f}s | RAM used={get_ram_used_gb():.2f} GB", flush=True)


def run_concurrent_pair(gpu_script: str, gpu_label: str, cpu_script: str, cpu_label: str, env: dict) -> None:
    """Run 1 GPU worker + 1 CPU worker concurrently if RAM < 11.5 GB, else fall back to sequential."""
    ram_used = get_ram_used_gb()
    print(f"\n=== RAM GATE CHECK: used={ram_used:.2f} GB (ceiling={RAM_LIMIT_GB:.2f} GB) ===", flush=True)
    if ram_used > RAM_LIMIT_GB:
        print(f"[RAM GATE TRIGGERED] RAM {ram_used:.2f} GB > {RAM_LIMIT_GB:.2f} GB -> sequential fallback!", flush=True)
        run_sequential([gpu_script], gpu_label, env)
        run_sequential([cpu_script], cpu_label, env)
        return

    print(f">>> [CONCURRENT START] GPU={gpu_label} + CPU={cpu_label}", flush=True)
    t0 = time.time()
    p_gpu = subprocess.Popen([sys.executable, "-u", gpu_script], env=env)
    p_cpu = subprocess.Popen([sys.executable, "-u", cpu_script], env=env)
    rc_gpu = p_gpu.wait()
    rc_cpu = p_cpu.wait()
    if rc_gpu != 0 or rc_cpu != 0:
        raise RuntimeError(f"Wave failed: {gpu_label} exit={rc_gpu}, {cpu_label} exit={rc_cpu}")
    print(f"<<< [CONCURRENT DONE] GPU={gpu_label} + CPU={cpu_label} | {time.time()-t0:.1f}s | RAM used={get_ram_used_gb():.2f} GB", flush=True)


def main() -> None:
    t_all = time.time()
    env = make_cpu_env()

    print("=== ITEM 6: ORIGINAL ORACLE + VIEW B ZOO ORCHESTRATOR START ===", flush=True)
    print(f"Initial RAM used: {get_ram_used_gb():.2f} GB | Thread caps: OMP=10, MKL=10, OPENBLAS=1, NUMEXPR=10", flush=True)

    # Step 1: Original Dataset 5-Fold Oracle + Outer-Train-Fold Augmentation Check
    run_sequential(["src/train_orig_oracle.py"], "Original_Dataset_Oracle", env)

    # Step 2: Zero-Leakage Invariance Audit on View B Features
    run_sequential(["src/build_view_b.py", "--verify"], "View_B_Zero_Leakage_Audit", env)

    # Wave A: xgb_view_b (GPU CUDA) + spline_gam_view_b (CPU 10 threads)
    run_concurrent_pair("src/train_view_b_xgb.py", "XGB_ViewB_CUDA", "src/train_view_b_spline.py", "SplineGAM_ViewB", env)

    # Wave B: cat_view_b (GPU) + lgb_view_b (CPU 10 threads)
    run_concurrent_pair("src/train_view_b_cat.py", "CatBoost_ViewB_GPU", "src/train_view_b_lgb.py", "LGBM_ViewB", env)

    # Wave C: Wide Nested-CV Re-Ensemble (Strategies A..G)
    run_sequential(["src/ensemble.py"], "Wide_Nested_CV_Ensemble", env)

    print(f"\n=== ITEM 6 COMPLETE IN {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
