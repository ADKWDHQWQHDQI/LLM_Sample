"""
==========================================================================
 RUN ALL MINI-GPT TESTS
==========================================================================

 Discovers and runs every test_chunk_*.py in the tests/ directory.

 Usage:
     python run_all_tests.py              ← run everything
     python run_all_tests.py --fast       ← skip slow tests (4.1, 4.2, 5.1)
     python run_all_tests.py --chunk 2.1  ← run only chunk 2.1

 The test files are organized by chunk:

   Chunk 1.1 — Data Pipeline & Tokenizer
   Chunk 1.2 — Token + Positional Embedding
   Chunk 2.1 — Single-Head Self-Attention
   Chunk 2.2 — Multi-Head Attention
   Chunk 2.3 — Feed-Forward + LayerNorm
   Chunk 2.4 — Full Transformer Block
   Chunk 3.1 — MiniGPT Model Class
   Chunk 3.2 — Loss Computation & Training Loop
   Chunk 4.1 — Train on Shakespeare
   Chunk 4.2 — Text Generation / Inference
   Chunk 5.1 — Analysis & Visualization

==========================================================================
"""

import sys
import os
import subprocess
import argparse
import time

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Project root = directory containing this script
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable  # same interpreter that's running this script


# ── Chunk ordering (for display and selective runs) ───────────────────
CHUNK_ORDER = [
    '1_1', '1_2',
    '2_1', '2_2', '2_3', '2_4',
    '3_1', '3_2',
    '4_1', '4_2',
    '5_1',
]

SLOW_CHUNKS = {'4_1', '4_2', '5_1'}


def run_test_file(test_path: str, verbose: bool = False) -> dict:
    """
    Run a single test file as a subprocess and return results.

    Returns dict with keys:
        returncode  – 0 = success, non-zero = failure
        stdout      – captured stdout
        stderr      – captured stderr
    """
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'

    result = subprocess.run(
        [PYTHON, '-u', test_path],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=600,  # 10-minute safety timeout per chunk
    )

    return {
        'returncode': result.returncode,
        'stdout': result.stdout or '',
        'stderr': result.stderr or '',
    }


def main():
    parser = argparse.ArgumentParser(description='Run MiniGPT tests')
    parser.add_argument('--fast', action='store_true',
                        help='Skip slow tests (chunks 4.1, 4.2, 5.1)')
    parser.add_argument('--chunk', type=str, default=None,
                        help='Run only this chunk (e.g., "2.1" or "2_1")')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Verbose — show full output from each test')
    args = parser.parse_args()

    # Determine which chunks to run
    if args.chunk:
        chunk_id = args.chunk.replace('.', '_')
        chunks_to_run = [chunk_id]
    elif args.fast:
        chunks_to_run = [c for c in CHUNK_ORDER if c not in SLOW_CHUNKS]
    else:
        chunks_to_run = CHUNK_ORDER

    print()
    print("=" * 65)
    print("  MINI-GPT  --  COMPLETE TEST SUITE")
    print("=" * 65)
    print()
    print(f"  Chunks to run: "
          f"{', '.join(c.replace('_', '.') for c in chunks_to_run)}")
    print(f"  Python:        {PYTHON}")
    print(f"  Test directory: tests/")
    print()

    tests_dir = os.path.join(PROJECT_ROOT, 'tests')
    overall_start = time.time()
    chunk_results = []
    any_failure = False

    for chunk_id in chunks_to_run:
        test_file = f'test_chunk_{chunk_id}.py'
        test_path = os.path.join(tests_dir, test_file)

        if not os.path.exists(test_path):
            print(f"  WARNING: {test_file} not found -- skipping")
            continue

        print(f"{'-' * 65}")
        print(f"  CHUNK {chunk_id.replace('_', '.')}  --  {test_file}")
        print(f"{'-' * 65}")

        chunk_start = time.time()

        try:
            result = run_test_file(test_path, verbose=args.verbose)
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT after 600s!")
            chunk_results.append((chunk_id, 0, 0, 600.0, 'TIMEOUT'))
            any_failure = True
            continue

        chunk_elapsed = time.time() - chunk_start
        passed = (result['returncode'] == 0)

        # Show output
        if args.verbose or not passed:
            if result['stdout'].strip():
                print(result['stdout'])
            if result['stderr'].strip():
                print(result['stderr'])
        else:
            # In non-verbose mode for passing tests, show last few lines
            lines = result['stdout'].strip().split('\n')
            # Show summary lines (usually last 5-10 lines have the results)
            summary_lines = lines[-min(8, len(lines)):]
            for line in summary_lines:
                print(f"  {line}")

        status = 'PASS' if passed else 'FAIL'
        if not passed:
            any_failure = True

        chunk_results.append((chunk_id, result['returncode'],
                              0, chunk_elapsed, status))

        print(f"\n  --> {status} in {chunk_elapsed:.1f}s")
        print()

    overall_elapsed = time.time() - overall_start

    # ── Summary ───────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("  TEST SUITE SUMMARY")
    print("=" * 65)
    print()
    print(f"  {'Chunk':<12} {'Time':>8} {'Status':>10}")
    print(f"  {'-' * 34}")

    for chunk_id, retcode, _, elapsed, status in chunk_results:
        label = f"  {chunk_id.replace('_', '.'):<12}"
        marker = "PASS" if status == "PASS" else "FAIL"
        print(f"{label} {elapsed:>7.1f}s   {marker:>6}")

    print(f"  {'-' * 34}")
    passed_count = sum(1 for r in chunk_results if r[4] == 'PASS')
    total_count = len(chunk_results)
    print(f"  {'TOTAL':<12} {overall_elapsed:>7.1f}s   "
          f"{passed_count}/{total_count} chunks passed")
    print()

    if not any_failure:
        print(f"  ALL {total_count} CHUNKS PASSED in {overall_elapsed:.1f}s")
    else:
        failed = [r[0].replace('_', '.') for r in chunk_results
                  if r[4] != 'PASS']
        print(f"  FAILED chunks: {', '.join(failed)}")

    print()
    print("=" * 65)

    sys.exit(0 if not any_failure else 1)


if __name__ == '__main__':
    main()
