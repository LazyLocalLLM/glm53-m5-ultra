"""Observe stock scheduler prefill calls without changing token selection or adding a GPU synchronization."""
import json
import os
from pathlib import Path
import time

from omlx.cli import main
from omlx.scheduler import PromptProcessingBatch, Scheduler


def install(path):
    state = {}
    prepared = False
    add = Scheduler.add_request
    step = Scheduler._step_prefill_chunk
    external = Scheduler._do_external_prefill
    process = Scheduler._process_batch_responses

    def note(begin, end, tokens):
        if tokens > 0:
            state.setdefault("begin", begin)
            state["end"] = end
            state["rows"] = state.get("rows", 0) + tokens

    def admit(scheduler, request):
        nonlocal prepared
        if not prepared:
            prompt = PromptProcessingBatch.prompt

            def timed_batch(batch, tokens):
                begin = time.time()
                value = prompt(batch, tokens)
                note(begin, time.time(), sum(map(len, tokens)))
                return value

            PromptProcessingBatch.prompt = timed_batch
            prepared = True
        value = add(scheduler, request)
        state.clear()
        state["request"] = request
        return value

    def timed_chunk(scheduler, chunk):
        before = chunk.tokens_processed
        begin = time.time()
        value = step(scheduler, chunk)
        note(begin, time.time(), chunk.tokens_processed - before)
        return value

    def timed_external(scheduler, request, tokens, *args, **kwargs):
        begin = time.time()
        value = external(scheduler, request, tokens, *args, **kwargs)
        note(begin, time.time(), len(tokens) - len(value[1]))
        return value

    def observe(scheduler, responses):
        reached = time.time()
        outputs, finished = process(scheduler, responses)
        request = state.get("request")
        if request is not None and any(out.request_id == request.request_id for out in outputs):
            started = getattr(request, "prefill_started_at", None)
            row = dict(id=request.request_id, input_tokens=len(request.prompt_token_ids), rows=state.get("rows", 0),
                       phase_begin=state.get("begin"), phase_end=state.get("end"), first_engine_output=reached,
                       scheduler_begin=time.time() - (time.monotonic() - started) if started else None,
                       temperature=request.sampling_params.temperature, top_p=request.sampling_params.top_p)
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            state.pop("request")
        return outputs, finished

    Scheduler.add_request = admit
    Scheduler._step_prefill_chunk = timed_chunk
    Scheduler._do_external_prefill = timed_external
    Scheduler._process_batch_responses = observe


if __name__ == "__main__":
    install(Path(os.environ["GLM_BENCH_PHASE_FILE"]))
    main()
