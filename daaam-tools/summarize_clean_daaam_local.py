"""Invoke the official region-summary pipeline with only a local provider adapter."""
import argparse,importlib.util,json,sys
from pathlib import Path
from local_responses_bridge import LocalResponsesBridge
p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);a=p.parse_args()
src=Path('/home/jialianzheng/daaam-runtime/reproduction-20261104/ros-ws/src/daaam/scripts/summarize_regions.py')
spec=importlib.util.spec_from_file_location('official_summarize_regions',src);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
b=LocalResponsesBridge();m.OpenAI=lambda:b
try:m.main.main(args=['--data-dir',a.data_dir,'--model-name',b.model],standalone_mode=False)
finally:Path(a.data_dir,'local-region-summary-calls.json').write_text(json.dumps({'provider':'local Qwen contrast, not paper GPT','calls':b.calls},ensure_ascii=False,indent=2))
