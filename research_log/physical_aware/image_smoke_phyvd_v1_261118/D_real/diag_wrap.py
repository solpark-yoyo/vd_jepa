import faulthandler, runpy, sys, time
faulthandler.dump_traceback_later(100, repeat=True, file=sys.stderr)
sys.argv = ["gen"] + sys.argv[1:]
t = time.time()
try:
    runpy.run_module("utils_local.jepa_reward.gen", run_name="__main__", alter_sys=True)
finally:
    print(f"[diag] gen finished after {time.time() - t:.1f} s", flush=True)
