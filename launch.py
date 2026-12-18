"""Multi-GPU scheduler that runs every experiment of the paper and writes every result the paper reports.

One command reproduces the paper; it runs all phases in the order their dependencies require:

    python launch.py --gpus 3 --workers 21          # 7 GPU worker processes per GPU
    bash scripts/run.sh                             # the same in the background; progress in logs/launch.log
    python launch.py --gpus 3 --workers 21 --phases baselines search     # selected phases only
    python launch.py --status                       # finished / total tasks of the phases of stages 1-6

Phases ('all' runs every phase; a tag names the folder results/<dataset>/<method>/<tag>/ of one configuration):
  phase       runs                                                                  results in the paper
  baselines   the 17 baselines, tag default (train_baselines.py)                    Tables 1-2, Fig. 5
  search      lambda, tau and K of the base configuration, selected on the          Fig. 7
              validation subjects (tags s1_*, s2_*, s3_*; search_hparams.py)
  main        base configuration (TCN context encoder, one-directional              Table 3 upper block,
              distillation), tag main, and its student without distillation,        Table 6 lower block
              tag nodistill
  ablation    components removed from the base configuration: abl_no_ctx,           Table 6 lower block
              abl_no_prompts, abl_static, abl_no_mixup, abl_no_ema
  kd          student of the base configuration distilled with KD, FitNets, RKD,    Table 3 upper block
              SP or LSP, tags kd_<method>_l<lambda>
  arch        the other architecture candidates: abl_gru (GRU, one-directional),    Table 6 upper block
              stud_nostopgrad (TCN, bidirectional), arch_gru_nosg (GRU, bidirectional)
  final       the candidate among main and the arch tags with the best teacher      Tables 1-3, Fig. 5,
              validation macro-F1 (results/<dataset>/selected_arch.json), trained   Table 6 upper block
              again with checkpoints: tags final and final_nodistill
  review      variants of the final configuration (rev_bi_logit, rev_bi_topo,       Tables 1 and 5,
              rev_eye_graph, rev_eye_readout) and film clips unseen in training     Table 6 upper block
              (tag clipout, CTD-GNet and five baselines); review_report.py:
              Wilcoxon / Holm tests of Tables 1, 5 and 6
  robust      missing and noisy eye data on the final and baseline checkpoints      Table 3 middle and lower
              (evaluate_robustness.py: robustness_final.csv)                        blocks, Table 7, Fig. 8
  graphs      learned graphs and eye attribution per scalp region on the final      Tables 8-9, Figs. 6, 9-11
              checkpoints (analyze_graphs.py: graphs_final.npz, graphs_final_stats.json,
              graphs_final_position.csv, graphs_final_regions.csv)
  efficiency  parameters, FLOPs and latency of the final configuration              Table 4
              (efficiency.py: efficiency_final.csv)
  summary     summarize.py --main_tag final: summary_all.csv (accuracy, macro-F1,   Tables 1-3, Table 6
              per-class F1, worst-subject accuracy) and tables_final.tex

One task = one configuration x one LOSO fold x one seed. `--workers` long-lived processes
(workers / gpus on each GPU) take GPU tasks from a shared queue, longest first, so the GPUs stay busy
until the end of each stage; `--cpu_workers` processes run the SVM / random-forest baselines in parallel.
Stages follow the dependencies between the experiments:
  stage 1  baselines, search stage 1 (lambda)          independent of each other
  stage 2  search stage 2 (tau)                        needs the stage-1 results
  stage 3  search stage 3 (K)                          needs the stage-2 results
  stage 4  main, ablation, kd, arch                    use the lambda / tau / K selected in stages 1-3
  stage 5  final, review                               use the architecture selected among main and the arch tags
  stage 6  robust, graphs                              need the final, final_nodistill and baseline checkpoints
  then     search report, robustness table, scalp regions of Table 9 (analyze_graphs.py --regions_only on the
           stored graphs), efficiency, summary and review report, run in the main process
A task whose result file exists is skipped, so after an interruption the same command continues where it stopped
(--overwrite runs every task again); the steps after stage 6 run for the named phases at the end of every call.
When runs that a later stage reads fail (search runs, architecture candidates, the final runs, and the baselines of
the phase robust), the later stages are not started; the same command (without --overwrite) retries the failed runs.
The GPU workers use the GPUs of CUDA_VISIBLE_DEVICES (all GPUs when it is not set), the first --gpus of them.
The phases efficiency and summary alone start no workers and also run without a GPU.
Every run uses window-level DE features, session-wise calibration and leave-one-subject-out folds; all
selection uses the validation subjects only. Results: results/<dataset>/<method>/<tag>/foldXX_subYY_seedZ.json.
Logs: logs/launch.log (progress, written by scripts/run.sh), logs/worker*.log, logs/failed_tasks.log.
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))       # repository root
PHASES = ['baselines', 'search', 'main', 'ablation', 'kd', 'arch', 'final', 'review', 'robust', 'graphs',
          'efficiency', 'summary']
# placeholder lambda / tau / K of the stage-4 and stage-5 task lists under --status, which only checks result paths
DEFAULT_HP = dict(lam=[1.0, 1.0, 1.0], tau=4.0, K=5)
GPU_BASELINES = ['eegnet', 'mmin', 'bdae', 'dcca', 'dcca_am', 'misa', 'tfn', 'lmf', 'bimodal_lstm', 'xattn',
                 'xattn_moddrop', 'rgnn', 'dgcnn', 'concat', 'eye_mlp']
CPU_BASELINES = ['svm', 'rf']
KD_METHODS = ['kd', 'fitnets', 'rkd', 'sp', 'lsp']
EVAL_TAG = 'final'                    # CTD-GNet tag evaluated by robust, graphs, efficiency and summary

# ============================================================================== experiment configuration
# Teacher options of every CTD-GNet run (train_loso.py): gated eye-movement node pathway, gated multimodal readout
# with an eye branch and eye-only / graph-only auxiliary heads, mixup, weight averaging, context vector as a third
# readout input, and the eye cue averaged over the current and the K preceding windows. Without --variant gru and
# with the stop-gradient this is the base configuration (TCN context encoder, one-directional distillation).
FINAL_TEACHER = ['--node_path', 'gated', '--eye_branch', '--aux_w', '0.5', '--mixup', '0.4', '--ema', '0.995',
                 '--ctx_readout', '--eye_pool']


def without(base, *flags):
    """`base` without the given options and their values."""
    out, i = [], 0
    while i < len(base):
        if base[i] in flags:
            i += 1
            if i < len(base) and not base[i].startswith('--'):
                i += 1
            continue
        out.append(base[i])
        i += 1
    return out


# components removed from the base configuration (Table 6, lower block); tag: options replacing FINAL_TEACHER
ABLATIONS = {
    'abl_no_ctx': FINAL_TEACHER + ['--variant', 'no_ctx'],
    'abl_no_prompts': FINAL_TEACHER + ['--variant', 'no_prompts'],
    'abl_static': FINAL_TEACHER + ['--variant', 'static'],
    'abl_no_mixup': without(FINAL_TEACHER, '--mixup'),
    'abl_no_ema': without(FINAL_TEACHER, '--ema'),
}
# models evaluated under missing / noisy eye data together with CTD-GNet (checkpoints of the baselines phase)
ROBUST_BASELINES = ['eye_mlp', 'concat', 'dcca_am', 'tfn', 'lmf', 'misa', 'xattn', 'xattn_moddrop', 'mmin',
                    'bimodal_lstm']
# architecture selection on the validation subjects: context encoder (TCN / GRU) x stop-gradient on the teacher
# side of the distillation losses (on = one-directional, off = bidirectional). The phase main runs 'main', the
# phase arch the other three; the phase final reruns the candidate with the best teacher validation macro-F1 with
# checkpoints (tags final, final_nodistill).
ARCH_CANDIDATES = {'main': [], 'abl_gru': ['--variant', 'gru'], 'stud_nostopgrad': ['--no_stopgrad'],
                   'arch_gru_nosg': ['--variant', 'gru', '--no_stopgrad']}
# variants of the final configuration (phase review, Table 6 upper block; report: review_report.py).
# Routes of the eye movements: the final teacher uses them in the edges, the nodes, the context-bank tokens and
# the GMU readout. 'rev_eye_readout' keeps only the readout route (an EEG graph with EEG-only context, fused
# late with the eye movements); 'rev_eye_graph' keeps every route except the readout. Bidirectional
# distillation with one loss only: logits (deep mutual learning) or topology.
REVIEW_CTD = {
    'rev_eye_readout': ['--no_eye_prompt', '--ctx_no_eye', '--node_path', 'none'],
    'rev_eye_graph': ['--readout_no_eye'],
    'rev_bi_logit': ['--losses', 'logit', '--no_stopgrad'],
    'rev_bi_topo': ['--losses', 'topo', '--no_stopgrad'],
}
# stimulus control (--clip_out, film clips unseen by every training and validation subject, Table 5): CTD-GNet in
# the final configuration and these baselines
REVIEW_CLIPOUT_BASELINES = ['eye_mlp', 'dgcnn', 'concat', 'bimodal_lstm', 'mmin']
# relative run time (CTD-GNet on SEED = 1); used for longest-first ordering and the ETA
COST = dict(ctd=1.0, svm=8.0, rf=0.5, eegnet=2.5, mmin=1.8, bdae=1.4, dcca=1.4, dcca_am=1.4, misa=0.8, tfn=0.4,
            lmf=0.4, bimodal_lstm=0.8, xattn=1.2, xattn_moddrop=1.2, rgnn=0.4, dgcnn=0.4, concat=0.3, eye_mlp=0.3,
            robust=3.0, graphs=3.0)
DS_COST = dict(seed=1.0, seed4=1.3)


# ============================================================================== task lists
def folds_of(ds):
    """Leave-one-subject-out folds of the dataset (test, validation and training subjects)."""
    from dataset.seed_dataset import loso_folds
    from utils.common import PROCESSED
    with open(os.path.join(PROCESSED, f'{ds}_meta.json')) as fh:
        return loso_folds(json.load(fh)['subjects'])


def hp_argv(h):
    return ['--lam', *[f'{x:g}' for x in h['lam']], '--tau', f"{h['tau']:g}", '--K', str(h['K'])]


def ctd_tasks(phase, ds, tag, extra, seeds, a):
    from utils.common import result_path
    out = []
    for f in folds_of(ds):
        for s in seeds:
            argv = ['--dataset', ds, '--tag', tag, '--folds', str(f['fold']), '--seeds', str(s), '--quiet',
                    '--processed', a.processed] + (['--overwrite'] if a.overwrite else []) + extra
            out.append(dict(phase=phase, kind='ctd', ds=ds, argv=argv, cost=COST['ctd'] * DS_COST[ds],
                            path=result_path(ds, 'ctd', tag, f['fold'], f['test'], s), label=f'{ds}/ctd/{tag}'))
    return out


def baseline_tasks(ds, method, a, tag='default', extra=()):
    from utils.common import result_path
    out = []
    seeds = [0] if method == 'svm' else a.seeds
    for f in folds_of(ds):
        for s in seeds:
            argv = ['--dataset', ds, '--method', method, '--tag', tag, '--folds', str(f['fold']), '--seeds', str(s),
                    '--quiet', '--processed', a.processed] + (['--overwrite'] if a.overwrite else []) + list(extra)
            if method == 'eegnet':          # 2.3 GB of raw segments stay in host RAM, not on the GPU
                argv.append('--raw_on_cpu')
            out.append(dict(phase='baselines', kind='base', ds=ds, argv=argv, cost=COST[method] * DS_COST[ds],
                            path=result_path(ds, method, tag, f['fold'], f['test'], s), label=f'{ds}/{method}/{tag}',
                            cpu=method in CPU_BASELINES))
    return out


def selected_hp(ds):
    """lambda / tau / K of the stage-4 and stage-5 runs: the winner of the search on the validation subjects."""
    from search_hparams import best_so_far
    best, table = best_so_far(ds, 3)
    if not table.get(3):
        raise SystemExit(f'{ds}: no stage-3 search results; run --phases search first')
    return best


def select_arch(ds, *, status=False):
    """Tag in ARCH_CANDIDATES with the best teacher validation macro-F1 (mean over folds of the seed means).
    Writes results/<ds>/selected_arch.json; None while a candidate is incomplete (only with status=True)."""
    from search_hparams import val_scores
    from utils.common import RESULTS
    n_folds = len(folds_of(ds))
    scores = {tag: val_scores(ds, tag) for tag in ARCH_CANDIDATES}
    missing = [t for t, s in scores.items() if s is None or s['n_folds'] < n_folds]
    if missing:
        if status:
            return None
        raise SystemExit(f'{ds}: incomplete results for {missing}; run --phases main arch first')
    best = max(scores, key=lambda t: scores[t]['teacher'])
    if status:
        return best
    print(f'\n{ds}: architecture selection on the validation subjects (teacher macro-F1)', flush=True)
    for tag, s in sorted(scores.items(), key=lambda kv: -kv[1]['teacher']):
        print(f"  {tag:<16} {' '.join(ARCH_CANDIDATES[tag]) or '(TCN, stop-gradient)':<28} "
              f"teacher {100 * s['teacher']:6.2f} | student {100 * s['student']:6.2f}"
              + ('   <- selected' if tag == best else ''), flush=True)
    os.makedirs(os.path.join(RESULTS, ds), exist_ok=True)
    with open(os.path.join(RESULTS, ds, 'selected_arch.json'), 'w') as fh:
        json.dump(dict(tag=best, options=ARCH_CANDIDATES[best], criterion='teacher validation macro-F1',
                       val_f1={t: dict(teacher=float(s['teacher']), student=float(s['student']))
                               for t, s in scores.items()}), fh, indent=1)
    return best


def nodistill_tag(tag):
    """Tag of the student trained without distillation that belongs to a CTD-GNet tag (final -> final_nodistill)."""
    return 'nodistill' if tag == 'main' else f'{tag}_nodistill'


def arch_options(ds):
    """Options of the selected architecture (results/<ds>/selected_arch.json), None before the selection."""
    from utils.common import RESULTS
    path = os.path.join(RESULTS, ds, 'selected_arch.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)['options']


def stage_tasks(stage, a, status=False):
    from search_hparams import best_so_far, stage_configs
    from utils.common import RESULTS
    ph, out = a.phases, []
    for ds in a.datasets:
        if stage == 1 and 'baselines' in ph:
            for m in CPU_BASELINES + GPU_BASELINES:
                if m in a.baselines:
                    out += baseline_tasks(ds, m, a)
        if stage in (1, 2, 3) and 'search' in ph:
            base = best_so_far(ds, stage - 1)[0]
            for tag, cfg in stage_configs(stage, base):
                out += ctd_tasks('search', ds, tag, ['--no_ckpt'] + hp_argv(cfg) + FINAL_TEACHER, [0], a)
        if stage == 4 and ({'main', 'ablation', 'kd', 'arch'} & set(ph)):
            h = DEFAULT_HP if status else selected_hp(ds)
            if not status:
                os.makedirs(os.path.join(RESULTS, ds), exist_ok=True)
                with open(os.path.join(RESULTS, ds, 'selected_hparams.json'), 'w') as fh:
                    json.dump(dict(h, source='search'), fh, indent=1)
            hp = hp_argv(h) + FINAL_TEACHER
            if 'main' in ph:
                out += ctd_tasks('main', ds, 'main', hp, a.seeds, a)
                out += ctd_tasks('main', ds, 'nodistill', hp + ['--distill', 'none'], a.seeds, a)
            if 'ablation' in ph:
                for tag, opts in ABLATIONS.items():
                    out += ctd_tasks('ablation', ds, tag, hp_argv(h) + opts + ['--no_ckpt'], a.seeds, a)
            if 'kd' in ph:
                for m in KD_METHODS:
                    for l in a.kd_lams:
                        out += ctd_tasks('kd', ds, f'kd_{m}_l{l}', hp + ['--distill', m, '--lam_kd', l, '--no_ckpt'],
                                         a.seeds, a)
            if 'arch' in ph:                         # 'main' is a run of the phase main
                for tag, opts in ARCH_CANDIDATES.items():
                    if tag != 'main':
                        out += ctd_tasks('arch', ds, tag, hp + opts + ['--no_ckpt'], a.seeds, a)
        if stage == 5 and ({'final', 'review'} & set(ph)):
            h = DEFAULT_HP if status else selected_hp(ds)
            sel = select_arch(ds, status=status)
            hp = hp_argv(h) + FINAL_TEACHER + (ARCH_CANDIDATES[sel] if sel else [])
            if 'final' in ph:
                out += ctd_tasks('final', ds, 'final', hp, a.seeds, a)
                out += ctd_tasks('final', ds, 'final_nodistill', hp + ['--distill', 'none'], a.seeds, a)
            if 'review' in ph:
                for tag, extra in REVIEW_CTD.items():
                    out += ctd_tasks('review', ds, tag, hp + extra + ['--no_ckpt'], a.seeds, a)
                out += ctd_tasks('review', ds, 'clipout', hp + ['--clip_out', '--no_ckpt'], a.seeds, a)
                for m in REVIEW_CLIPOUT_BASELINES:
                    for t in baseline_tasks(ds, m, a, tag='clipout', extra=['--clip_out']):
                        out.append(dict(t, phase='review'))
        if stage == 6 and 'robust' in ph:
            out.append(dict(phase='robust', kind='robust', ds=ds, cost=COST['robust'], label=f'{ds}/robust/{EVAL_TAG}',
                            path=os.path.join(RESULTS, ds, f'robustness_{EVAL_TAG}.csv'),
                            payload=dict(dataset=ds, ctd_tag=EVAL_TAG, baselines=ROBUST_BASELINES,
                                         baseline_tags=['default'] * len(ROBUST_BASELINES), draws=5,
                                         processed=a.processed, device='auto')))
        if stage == 6 and 'graphs' in ph:
            out.append(dict(phase='graphs', kind='graphs', ds=ds, cost=COST['graphs'], label=f'{ds}/graphs/{EVAL_TAG}',
                            path=os.path.join(RESULTS, ds, f'graphs_{EVAL_TAG}.npz'),
                            payload=dict(dataset=ds, tag=EVAL_TAG, nodistill_tag=nodistill_tag(EVAL_TAG),
                                         processed=a.processed, device='auto')))
    return out


# ============================================================================== workers
def run_task(t):
    import argparse as ap
    if t['kind'] == 'ctd':
        import train_loso
        train_loso.run_experiment(train_loso.get_parser().parse_args(t['argv']))
    elif t['kind'] == 'base':
        import train_baselines
        train_baselines.run_experiment(train_baselines.get_parser().parse_args(t['argv']))
    elif t['kind'] == 'robust':
        import evaluate_robustness
        evaluate_robustness.evaluate(ap.Namespace(**t['payload']))
    elif t['kind'] == 'graphs':
        import analyze_graphs
        analyze_graphs.analyse(ap.Namespace(**t['payload']))


def worker(wid, gpu, threads, task_q, result_q, log_dir):
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    os.environ['OMP_NUM_THREADS'] = str(threads)
    name = 'cpu' if gpu is None else f'gpu{gpu}'
    log = open(os.path.join(log_dir, f'worker{wid:02d}_{name}.log'), 'a', buffering=1)
    sys.stdout = sys.stderr = log
    sys.path.insert(0, ROOT)
    import torch
    torch.set_num_threads(threads)
    while True:
        t = task_q.get()
        if t is None:
            break
        result_q.put(('start', wid, t['label'], t['cost'], True, 0.0, ''))
        t0 = time.time()
        print(f"\n### {time.strftime('%m-%d %H:%M:%S')} {t['label']} {' '.join(t.get('argv', []))}", flush=True)
        try:
            run_task(t)
            result_q.put(('end', wid, t['label'], t['cost'], True, time.time() - t0, ''))
        except BaseException:
            tb = traceback.format_exc()
            print(tb, flush=True)
            result_q.put(('end', wid, t['label'], t['cost'], False, time.time() - t0, tb))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Pool:
    """Long-lived workers: `n_gpu` on the GPUs (round robin) and `n_cpu` CPU-only ones."""

    def __init__(self, a):
        self.a, self.ctx = a, mp.get_context('spawn')
        self.queues = dict(gpu=self.ctx.Queue(), cpu=self.ctx.Queue())
        self.result_q = self.ctx.Queue()
        self.spec = {i: ('gpu', a.gpu_ids[i % a.gpus], a.threads) for i in range(a.workers)}
        self.spec.update({a.workers + i: ('cpu', None, 1) for i in range(a.cpu_workers)})
        self.procs, self.inflight = {}, {}
        for wid in self.spec:
            self.spawn(wid)

    def spawn(self, wid):
        kind, gpu, threads = self.spec[wid]
        p = self.ctx.Process(target=worker, args=(wid, gpu, threads, self.queues[kind], self.result_q, self.a.log_dir))
        p.start()
        self.procs[wid] = p

    def reap(self):
        """Tasks of workers that died (e.g. killed when out of memory) count as failed; the worker is restarted."""
        lost = []
        for wid, p in list(self.procs.items()):
            if not p.is_alive():
                if wid in self.inflight:
                    lost.append(self.inflight.pop(wid))
                self.spawn(wid)
        return lost

    def close(self, abort=False):
        """Stops the workers after the queued tasks, or at once with abort (e.g. after Ctrl-C)."""
        if abort:
            for q in self.queues.values():
                q.cancel_join_thread()                  # queued tasks are dropped at exit
            for p in self.procs.values():
                p.terminate()
        else:
            for wid, (kind, _, _) in self.spec.items():
                self.queues[kind].put(None)
        for p in self.procs.values():
            p.join()


def hms(s):
    s = int(s)
    return f'{s // 3600}h{s % 3600 // 60:02d}m'


def blocks_later_stages(label, a):
    """True for a failed task that a later stage reads: the search runs and the architecture candidates (selection
    of the hyperparameters and of the architecture), the final runs (checkpoints of the phases robust and graphs)
    and, with the phase robust, the runs of ROBUST_BASELINES."""
    _, method, tag = label.split('/')
    if method == 'ctd':
        return (tag.startswith(('s1_', 's2_', 's3_')) or tag in ARCH_CANDIDATES
                or tag in (EVAL_TAG, nodistill_tag(EVAL_TAG)))
    return method in ROBUST_BASELINES and tag == 'default' and 'robust' in a.phases


def run_stage(name, tasks, pool, a):
    """Runs the tasks without a result file (all tasks with --overwrite); returns the labels of the failed ones."""
    import queue
    todo = [t for t in tasks if a.overwrite or not os.path.exists(t['path'])]
    print(f"\n=== {name}: {len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run "
          f"({time.strftime('%m-%d %H:%M')})", flush=True)
    if not todo:
        return []
    for t in sorted(todo, key=lambda t: -t['cost']):                  # longest first
        pool.queues['cpu' if t.get('cpu') else 'gpu'].put(t)
    total_cost = sum(t['cost'] for t in todo)
    done = failed = 0
    failed_labels = []
    done_cost, t0, last_check = 0.0, time.time(), time.time()
    while done + failed < len(todo):
        msgs = []
        try:
            msgs.append(pool.result_q.get(timeout=30))
        except queue.Empty:
            pass
        if time.time() - last_check > 60:                              # look for dead workers once a minute
            last_check = time.time()
            for label, cost in pool.reap():
                print(f'[{name}] worker died while running {label} (out of memory?) - restarted', flush=True)
                msgs.append(('end', None, label, cost, False, 0.0, 'worker process died'))
        for msg, wid, label, cost, ok, dt, tb in msgs:
            if msg == 'start':
                pool.inflight[wid] = (label, cost)
                continue
            pool.inflight.pop(wid, None)
            done_cost += cost
            if ok:
                done += 1
            else:
                failed += 1
                failed_labels.append(label)
                with open(os.path.join(a.log_dir, 'failed_tasks.log'), 'a') as fh:
                    fh.write(f"\n### {time.strftime('%m-%d %H:%M:%S')} {label}\n{tb}")
            el = time.time() - t0
            eta = el / done_cost * (total_cost - done_cost) if done_cost else 0
            if done + failed == len(todo) or (done + failed) % a.print_every == 0 or not ok:
                print(f"[{name}] {done + failed}/{len(todo)} done ({failed} failed) | elapsed {hms(el)} | "
                      f"ETA {hms(eta)} | last {label} {dt:.0f}s{'' if ok else ' FAILED'}", flush=True)
    return failed_labels


def final_steps(a):
    """Reports and CPU analyses of the named phases, in the main process; returns the number of failed steps."""
    from utils.common import RESULTS
    py = sys.executable
    cmds = []
    if 'search' in a.phases:
        cmds += [[py, 'search_hparams.py', '--dataset', ds, '--report'] for ds in a.datasets]
    if 'robust' in a.phases:
        cmds.append([py, 'evaluate_robustness.py', '--print_only', '--ctd_tag', EVAL_TAG])
    if 'graphs' in a.phases:            # Table 9 from graphs_final.npz, also when the graphs task was skipped
        cmds += [[py, 'analyze_graphs.py', '--dataset', ds, '--tag', EVAL_TAG, '--regions_only']
                 for ds in a.datasets if os.path.exists(os.path.join(RESULTS, ds, f'graphs_{EVAL_TAG}.npz'))]
    if 'efficiency' in a.phases:
        for ds in a.datasets:
            opts = arch_options(ds)
            if opts is None:
                print(f'\n{ds}: efficiency skipped, no results/{ds}/selected_arch.json (written by the phase final)',
                      flush=True)
                continue
            cmds.append([py, 'efficiency.py', '--dataset', ds,
                         '--ctd_args=' + ' '.join(FINAL_TEACHER + opts), '--out', f'efficiency_{EVAL_TAG}.csv'])
    if 'summary' in a.phases:
        cmds += [[py, 'summarize.py', '--dataset', ds, '--main_tag', EVAL_TAG] for ds in a.datasets]
    if 'review' in a.phases:
        cmds.append([py, 'review_report.py'])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu_ids[0]) if a.gpu_ids else None     # None: inherited
    n_failed = 0
    for c in cmds:
        print(f"\n=== {' '.join(c[1:])}", flush=True)
        if subprocess.run(c, cwd=ROOT, env=env).returncode != 0:
            print(f"=== FAILED: {' '.join(c[1:])}", flush=True)
            n_failed += 1
    print(f'\nresults: {RESULTS}', flush=True)
    return n_failed


def status(a):
    for stage in range(1, 7):
        tasks = stage_tasks(stage, a, status=True)
        for t_phase in PHASES:
            sel = [t for t in tasks if t['phase'] == t_phase]
            if sel:
                d = sum(os.path.exists(t['path']) for t in sel)
                print(f'stage {stage}  {t_phase:<10} {d:5d} / {len(sel):5d} done')


def main(a):
    failed = 0
    if a.use_workers:                   # stages 1-6; without them (efficiency, summary) only the steps below run
        pool = Pool(a)
        print(f"{a.workers} GPU workers on GPU(s) {','.join(a.gpu_ids[:a.gpus])}, {a.cpu_workers} CPU workers | "
              f"datasets {a.datasets} | phases {a.phases} | data {a.processed}", flush=True)
        names = {1: 'stage 1: baselines / search-1', 2: 'stage 2: search-2 (tau)', 3: 'stage 3: search-3 (K)',
                 4: 'stage 4: main / nodistill / ablation / kd / arch',
                 5: 'stage 5: final / review (selected architecture)', 6: 'stage 6: robust / graphs'}
        try:
            for stage in range(1, 7):
                lost = run_stage(names[stage], stage_tasks(stage, a), pool, a)
                failed += len(lost)
                blocking = sorted({label for label in lost if blocks_later_stages(label, a)})
                if blocking and stage < 6:
                    print(f"\nstages {stage + 1}-6 not started: they need the failed runs of {', '.join(blocking)}. "
                          f"Run the same command again{' without --overwrite' if a.overwrite else ''} to retry "
                          f"them.", flush=True)
                    break
        except BaseException:           # Ctrl-C or an error: the workers stop without running the queued tasks
            pool.close(abort=True)
            raise
        pool.close()
    failed_steps = final_steps(a)
    print(f"\nfinished {time.strftime('%m-%d %H:%M')}, {failed} failed task(s)"
          + (f" - see {os.path.join(a.log_dir, 'failed_tasks.log')}" if failed else '')
          + (f', {failed_steps} failed report step(s)' if failed_steps else ''), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phases', nargs='+', default=['all'], choices=['all'] + PHASES,
                    help="'all' = " + ' '.join(PHASES))
    ap.add_argument('--datasets', nargs='+', default=['seed4', 'seed'], choices=['seed', 'seed4'])
    ap.add_argument('--gpus', type=int, default=3, help='GPUs used (the first ones of CUDA_VISIBLE_DEVICES)')
    ap.add_argument('--workers', type=int, default=12, help='GPU worker processes (spread over the GPUs)')
    ap.add_argument('--cpu_workers', type=int, default=3, help='processes for the SVM / random-forest baselines')
    ap.add_argument('--threads', type=int, default=2, help='CPU threads per GPU worker')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--kd_lams', nargs='+', default=['0.1', '0.5', '1', '2'])
    ap.add_argument('--baselines', nargs='+', default=CPU_BASELINES + GPU_BASELINES,
                    choices=CPU_BASELINES + GPU_BASELINES)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--print_every', type=int, default=10)
    ap.add_argument('--status', action='store_true')
    a = ap.parse_args()
    a.phases = list(PHASES) if 'all' in a.phases else a.phases
    a.use_workers = bool(set(a.phases) - {'efficiency', 'summary'})    # phases with tasks of stages 1-6
    a.gpu_ids = []
    if not a.status:
        if min(a.gpus, a.workers, a.cpu_workers, a.threads, a.print_every) < 1:
            ap.error('--gpus, --workers, --cpu_workers, --threads and --print_every must be at least 1')
        import torch
        # GPUs this process may use, as the workers must name them: CUDA_VISIBLE_DEVICES if set, else 0..n-1
        n_visible = torch.cuda.device_count()
        mask = os.environ.get('CUDA_VISIBLE_DEVICES')
        ids = [d.strip() for d in mask.split(',')] if mask else [str(i) for i in range(n_visible)]
        a.gpu_ids = ids[:n_visible]
        if a.use_workers and a.gpus > len(a.gpu_ids):
            ap.error(f'--gpus {a.gpus}, but PyTorch sees {len(a.gpu_ids)} GPU(s)'
                     + (f' (CUDA_VISIBLE_DEVICES={mask})' if mask is not None else ''))
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from utils.common import LOGS, PROCESSED          # data/processed and logs/ under the repository root
    a.processed = PROCESSED
    a.log_dir = LOGS
    os.makedirs(a.log_dir, exist_ok=True)
    if a.status:
        status(a)
    else:
        main(a)
