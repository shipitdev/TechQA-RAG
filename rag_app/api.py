"""Session-isolated API. Only approved answers leave the worker."""
from __future__ import annotations
import asyncio
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from dotenv import load_dotenv
from rag_app.state import SessionStore, AnswerCache
from rag_app.observability import persist_run
from rag_app.tracing import trace_span
from rag_app.generation import MODEL, PROMPT_VERSION, configured_provider, AnswerGenerator, GenerationError

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')

class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    regenerate: bool = False


class Feedback(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: uuid.UUID
    helpful: bool = Field(strict=True)
    comment: str = Field(default='', max_length=2000)


def create_app(retriever=None, generator=None, resolver=None, provider=None):
    app = FastAPI(title='TechQA evidence workspace')
    serial = threading.Lock()
    admission = threading.BoundedSemaphore(5)
    sessions = SessionStore()
    answers = AnswerCache()
    feedback_runs = AnswerCache(ttl_seconds=1800, max_entries=256, max_bytes=32 * 1024**2)
    limits = defaultdict(deque)
    limiter_lock = threading.Lock()
    feedback_lock = threading.Lock()
    runtime = {'retriever': retriever, 'generator': generator, 'resolver': resolver, 'provider': provider}

    def pipeline_version():
        """Invalidate exact answers when data, runtime code, or UI library changes."""
        files = [ROOT / 'data/sources/manifest.json',
                 ROOT / 'data/retrieval_runs/gemma2_structured_512_html_v1/config.json',
                 ROOT / 'data/tokenizers/bge_wordpiece/source.json',
                 ROOT / 'models-embeddings.json']
        files += sorted((ROOT / 'rag_app').glob('*.py'))
        files += [ROOT / 'scripts/context_selection.py', ROOT / 'data/indexes/active.json']
        library = ROOT / 'frontend/src/lib'
        if library.is_dir():
            files += sorted(path for path in library.rglob('*') if path.is_file())
        digest = hashlib.sha256()
        for path in files:
            if path.is_file():
                digest.update(path.relative_to(ROOT).as_posix().encode())
                digest.update(path.read_bytes())
        return digest.hexdigest()

    def write_metrics(record, private_trace=None):
        persist_run(ROOT,record,private_trace)

    def dependencies():
        if runtime['retriever'] is not None and retriever is None:
            active = ROOT/'data/indexes/active.json'
            current = json.loads(active.read_text()) if active.exists() else None
            if getattr(runtime['retriever'],'index_manifest',None) != current:
                runtime['retriever'].close()
                runtime['retriever'] = None
        if runtime['retriever'] is None:
            from rag_app.retriever import Retriever
            runtime['retriever'] = Retriever()
        if runtime['generator'] is None:
            provider = configured_provider()
            runtime['provider'] = provider
            runtime['generator'] = AnswerGenerator(provider.json_call)
            from rag_app.generation import ConversationResolver, history_summarizer
            runtime['resolver'] = ConversationResolver(provider.json_call)
            sessions.summarizer = history_summarizer(provider.json_call)
            from tokenizers import Tokenizer
            reference = Tokenizer.from_file(str(ROOT / 'data/tokenizers/bge_wordpiece/tokenizer.json'))
            sessions.token_counter = lambda text: len(reference.encode(text, add_special_tokens=False).ids)
        return runtime['retriever'], runtime['generator']

    @app.get('/health/live')
    def live():
        return {'status': 'ok'}

    @app.get('/health/ready')
    def ready():
        if retriever is not None:
            return {'status': 'ready', 'presentation': 'direct_' + os.getenv('RAG_LLM_PROVIDER', 'groq'), 'provider': os.getenv('RAG_LLM_PROVIDER', 'groq')}
        try:
            configured_provider()
        except GenerationError:
            raise HTTPException(503, 'Model provider is not configured') from None
        try:
            from rag_app.retriever import Retriever
            check = Retriever()
            try:
                check.check_assets()
                identity = check.index_identity()
            finally:
                check.close()
        except Exception:
            raise HTTPException(503, 'Qdrant/source import is not ready') from None
        return {'status': 'ready', 'presentation': 'direct_' + os.getenv('RAG_LLM_PROVIDER', 'groq'), 'provider': os.getenv('RAG_LLM_PROVIDER', 'groq'), 'models': 'lazy-loaded on first request', 'index': identity, 'tracing': bool(os.getenv('LANGSMITH_API_KEY')) and os.getenv('LANGSMITH_TRACING', 'true').lower() == 'true'}

    @app.post('/session/end')
    def end(request: Request):
        origin = request.headers.get('origin')
        allowed = os.getenv('APP_ORIGIN', 'http://localhost:3000')
        if origin and origin != allowed:
            raise HTTPException(403, 'Origin not allowed')
        sid = request.cookies.get('techqa_session', '')
        sessions.end(sid); answers.clear_session(sid); feedback_runs.clear_session(sid)
        from fastapi.responses import JSONResponse
        response = JSONResponse({'status': 'cleared'})
        response.delete_cookie('techqa_session')
        return response

    @app.post('/feedback')
    def feedback(body: Feedback, request: Request):
        origin = request.headers.get('origin')
        if origin and origin != os.getenv('APP_ORIGIN', 'http://localhost:3000'):
            raise HTTPException(403, 'Origin not allowed')
        session = sessions.get(request.cookies.get('techqa_session', ''))
        snapshot = feedback_runs.get(session.id, str(body.request_id), session_expires_at=session.expires_at) if session else None
        if snapshot is None:
            raise HTTPException(404, 'This run is unavailable in the current session')
        from rag_app.feedback import record_feedback
        try:
            with feedback_lock:
                record = record_feedback(ROOT, snapshot, body.helpful, body.comment.strip())
        except OSError:
            raise HTTPException(503, 'Feedback could not be saved. Please retry.') from None
        return {'status': 'saved', 'review_status': record['review_status']}

    @app.post('/ask')
    async def ask(body: Ask, request: Request):
        if not body.question.strip():
            raise HTTPException(422, 'Question cannot be blank')
        origin = request.headers.get('origin')
        allowed = os.getenv('APP_ORIGIN', 'http://localhost:3000')
        if origin and origin != allowed:
            raise HTTPException(403, 'Origin not allowed')
        session = sessions.get(request.cookies.get('techqa_session', '')) or sessions.create()
        ip = request.client.host if request.client else 'local'
        now = time.monotonic()
        with limiter_lock:
            for old_key, items in list(limits.items()):
                while items and items[0] <= now - 60: items.popleft()
                if not items: del limits[old_key]
            for key in ['session:' + session.id, 'ip:' + ip]:
                items = limits[key]
                if len(items) >= 10: raise HTTPException(429, 'Please wait before asking again')
            for key in ['session:' + session.id, 'ip:' + ip]: limits[key].append(now)
        if not admission.acquire(blocking=False):
            raise HTTPException(429, 'The workspace is busy; please try again shortly')
        events = queue.Queue()
        cancelled = threading.Event()
        rid = str(uuid.uuid4())
        started = time.monotonic()
        deadline = started + 180

        def stopped():
            return cancelled.is_set() or time.monotonic() >= deadline

        def emit(kind, value):
            if not stopped(): events.put((kind, value))

        def run_worker():
            acquired = False
            result = None
            provider = None
            provider_calls = []
            completed = False
            private_trace = None
            generate = None
            retrieved = None
            question = body.question
            try:
                emit('stage', {'stage': 'queued'})
                acquired = serial.acquire(timeout=30)
                if not acquired: raise TimeoutError()
                if stopped(): return
                retrieve, generate = dependencies()
                if hasattr(generate, "trace"):
                    generate.trace.clear()
                    generate.on_progress = lambda stage: emit('stage', {'stage': stage})
                if stopped(): return
                provider = runtime.get('provider')
                if provider:
                    provider.usage.clear()
                    provider.attempts.clear()
                    provider.deadline = started + 180
                context = sessions.context(session.id)
                question = body.question
                dependent = False
                cached = None
                regen = body.regenerate or bool(re.fullmatch(r'\s*(?:no[,!.]?\s*)?(?:please\s*)?(?:re-?generate(?:\s+it)?(?:\s+again)?|generate\s+it\s+again)[.!]?\s*', question, re.I))
                identity_base = {'pipeline': pipeline_version(),
                                 'index': retrieve.index_identity() if hasattr(retrieve, 'index_identity') else 'injected_test_index',
                                 'model': provider.model if provider else MODEL,
                                 'prompt': PROMPT_VERSION, 'generation': {'provider': provider.provider if provider else 'injected',
                                 'max_output_tokens': provider.max_tokens if provider else 1500,
                                 'thinking': getattr(provider, 'thinking', None)}}
                def cache_identity(resolved_question, is_dependent):
                    return {'question': resolved_question,
                            'context': ({'summary': context['summary'], 'exchanges': [vars(x) for x in context['exchanges']]}
                                        if is_dependent else None), **identity_base}
                if regen:
                    if not context['exchanges']:
                        raise ValueError('There is no previous answer to regenerate')
                    question = context['exchanges'][-1].question
                elif context['exchanges'] and runtime.get('resolver'):
                    standalone_identity = cache_identity(body.question, False)
                    standalone = answers.get(session.id, standalone_identity, session_expires_at=session.expires_at)
                    if standalone:
                        identity = standalone_identity
                        cached = standalone
                        result = dict(standalone)
                        result['metrics'] = {'answer_cache_hit': True, 'regenerated': False}
                        with trace_span('Pipeline / Exact answer cache', inputs={'question': body.question, 'bypass': False}) as span:
                            if span:
                                span.end(outputs={'state': 'hit', 'lookup': 'standalone_pre_followup'})
                    else:
                        if stopped(): return
                        emit('stage', {'stage': 'understanding_followup'})
                        with trace_span('Pipeline / Resolve follow-up', inputs={'question': question}) as span:
                            resolved = runtime['resolver'].resolve(question, context)
                            if span:
                                span.end(outputs=resolved)
                        if stopped(): return
                        if resolved.get('needs_clarification'):
                            result = {'status': 'needs_clarification', 'answer': 'Please clarify the product, version, or issue you mean.', 'sources': [], 'withholding_reason': 'followup_clarification_required'}
                        else:
                            dependent = bool(resolved.get('dependent'))
                            question = resolved['question'] if dependent else body.question
                if cached is None:
                    identity = cache_identity(question, dependent)
                    cache_bypass = regen or result is not None
                    with trace_span('Pipeline / Exact answer cache', inputs={'question': question, 'bypass': cache_bypass}) as span:
                        cached = None if cache_bypass else answers.get(session.id, identity, session_expires_at=session.expires_at)
                        if span:
                            span.end(outputs={'state': 'bypassed' if cache_bypass else 'hit' if cached else 'miss'})
                    if cached:
                        result = dict(cached)
                        result['metrics'] = {'answer_cache_hit': True, 'regenerated': False}
                if result is None:
                    emit('stage', {'stage': 'searching_and_selecting_evidence'})
                    if stopped(): return
                    with trace_span('Pipeline / Retrieval', inputs={'question': question}) as span:
                        retrieved = retrieve.retrieve(question)
                        if span:
                            span.end(outputs=retrieved)
                    if stopped(): return
                    sources = retrieved['sources']
                    emit('stage', {'stage': 'selected_evidence', 'message': f'Selected {len(sources)} evidence excerpts'})
                    emit('evidence', {'sources': sources})
                    generation_started = time.monotonic()
                    emit('stage', {'stage': 'writing_and_verifying'})
                    if stopped(): return
                    answer = generate.generate(question, sources) if sources else {'status': 'insufficient_evidence', 'answer': 'No supporting evidence was retrieved.', 'citations': [], 'withholding_reason': 'no_evidence'}
                    if stopped(): return
                    generation_ms = round((time.monotonic()-generation_started)*1000,2)
                    trace = list(getattr(generate,'trace',[]))
                    private_trace = {'question':question,'retrieval':retrieved,'generation':trace}
                    answer = {key: answer[key] for key in ('status', 'answer', 'citations', 'withholding_reason') if key in answer}
                    generation_stages = [
                        {'stage': step['stage'], 'milliseconds': step.get('milliseconds'),
                         'verdict': step.get('result', {}).get('verdict'),
                         'supported': step.get('result', {}).get('supported'),
                         'unsupported_claim_count': len(step.get('result', {}).get('unsupported_claims', []))}
                        for step in trace
                    ]
                    result = {
                        **answer, 'sources': sources,
                        'metrics': {
                            **retrieved.get('metrics', {}),
                            'context_tokens': retrieved.get('context_tokens'),
                            'generation_ms': generation_ms, 'index': identity['index'],
                            'prompt_version': PROMPT_VERSION, 'generation_stages': generation_stages,
                            'answer_cache_hit': False, 'regenerated': regen,
                        },
                    }
                    if result['status'] == 'answered' and os.getenv('ENABLE_GENUI', '1') == '1' and runtime.get('provider'):
                        if stopped(): return
                        emit('stage', {'stage': 'validating_presentation'})
                        from rag_app.presentation import generate_presentation
                        with trace_span('Pipeline / OpenUI presentation', inputs={'answer': result['answer'],
                                    'citations': result['citations']}) as span:
                            result['openui'] = generate_presentation(result, question, generate)
                            if span:
                                span.end(outputs={'openui': result['openui'],
                                                  'error': result['metrics'].get('presentation_error')})
                if stopped() or sessions.get(session.id) is None: return
                sessions.add_exchange(session.id, question, result['answer'], commit_if=lambda: not stopped())
                if stopped() or sessions.get(session.id) is None: return
                if not cached and result['status'] == 'answered':
                    answers.put(session.id, identity, result, session_expires_at=session.expires_at)
                result['request_id'] = rid
                result.setdefault('metrics', {})['total_ms'] = round((time.monotonic() - started) * 1000, 2)
                if result.get('withholding_reason'):
                    result['metrics']['withholding_reason'] = result['withholding_reason']
                result['presentation_status'] = ('direct_' + os.getenv('RAG_LLM_PROVIDER', 'groq')) if result.get('openui') else 'verified_text_fallback'
                provider = runtime.get('provider')
                if provider:
                    provider_calls = list(provider.usage)
                    result['metrics']['provider_calls'] = provider_calls
                    result['metrics']['http_attempts'] = list(provider.attempts)
                    provider.usage.clear()
                from langsmith import get_current_run_tree
                root_run = get_current_run_tree()
                if root_run:
                    try:
                        result['langsmith_url'] = root_run.get_url()
                    except Exception:
                        pass
                    result['metrics']['total_ms'] = round((time.monotonic() - started) * 1000, 2)
                    root_run.end(outputs=result)
                feedback_runs.put(session.id, rid, {
                    'question': body.question, 'resolved_question': question, 'result': result,
                    'pipeline_version': identity['pipeline'], 'prompt_version': PROMPT_VERSION,
                    'model': identity['model'], 'index': identity['index'], 'private_trace': private_trace,
                }, session_expires_at=session.expires_at)
                emit('final', result)
                write_metrics({'request_id': rid, 'status': result['status'], 'metrics': result['metrics']},private_trace)
                completed = True
            except Exception as exc:
                provider_messages = {
                    'http_402': 'Model provider credits need attention. Check your provider account before retrying.',
                    'http_429': 'Model provider quota was reached. Retry after your provider quota resets.',
                    'quota_deadline': 'Model provider quota will not reset within this request. Try again after it resets.',
                    'transport_TimeoutError': 'The model provider did not respond before the time limit. No answer was released.',
                    'transport_ReadTimeout': 'The model provider did not respond before the time limit. No answer was released.',
                }
                if isinstance(exc, GenerationError):
                    message = provider_messages.get(exc.category, 'Answer generation failed; please retry.')
                elif isinstance(exc, ValueError):
                    message = 'The request could not be completed safely. Check the product, version and local service readiness.'
                else:
                    message = 'A dependency failed; please retry or check local service readiness.'
                if provider:
                    provider_calls = list(provider.usage)
                    provider.usage.clear()
                metrics = {'provider_calls': provider_calls,
                           'http_attempts': list(provider.attempts) if provider else [],
                           'failed_provider_calls': int(isinstance(exc, GenerationError)), 'error_category': exc.category if isinstance(exc, GenerationError) else type(exc).__name__}
                from langsmith import get_current_run_tree
                root_run = get_current_run_tree()
                if root_run:
                    root_run.end(outputs={'status': 'error', 'metrics': metrics}, error=metrics['error_category'])
                trace_url = None
                if root_run:
                    try:
                        trace_url = root_run.get_url()
                    except Exception:
                        pass
                emit('error', {'message': message[:220], 'request_id': rid, 'metrics': metrics, 'langsmith_url': trace_url})
                private_trace = {'question': question, 'retrieval': retrieved,
                                 'generation': list(getattr(generate, 'trace', []))}
                write_metrics({'request_id': rid, 'status': 'error', 'metrics': metrics}, private_trace)
                completed = True
            finally:
                if generate is not None and hasattr(generate, "on_progress"):
                    generate.on_progress = None
                if provider:
                    if not completed:
                        provider_calls = list(provider.usage)
                    provider.usage.clear()
                    provider.attempts.clear()
                if not completed:
                    write_metrics({'request_id': rid, 'status': 'cancelled_or_timed_out',
                                   'metrics': {'provider_calls': provider_calls}})
                if acquired: serial.release()
                admission.release()
                emit('done', {})

        def worker():
            with trace_span('Pipeline / Question', inputs={'question': body.question, 'regenerate': body.regenerate}, run_id=uuid.UUID(rid), metadata={'model': os.getenv('TOKENHARBOR_MODEL', MODEL) if os.getenv('RAG_LLM_PROVIDER') == 'tokenharbor' else MODEL, 'prompt_version': PROMPT_VERSION, 'pipeline_sha256': pipeline_version(), 'thread_id': 'TechQA / session / ' + hashlib.sha256(session.id.encode()).hexdigest()[:24]}) as run:
                run_worker()
                if run and not run.outputs:
                    run.end(outputs={'status': 'cancelled_or_timed_out'})

        threading.Thread(target=worker, daemon=True).start()
        async def stream():
            try:
                while True:
                    if await request.is_disconnected(): break
                    if time.monotonic() >= deadline:
                        yield 'event: error\ndata: ' + json.dumps({'message': 'Request deadline exceeded', 'request_id': rid}) + '\n\n'
                        break
                    try: kind, payload = events.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(.05); continue
                    if kind == 'done': break
                    yield 'event: ' + kind + '\ndata: ' + json.dumps(payload) + '\n\n'
            finally: cancelled.set()
        response = StreamingResponse(stream(), media_type='text/event-stream', headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})
        response.set_cookie('techqa_session', session.id, httponly=True, samesite='strict', secure=allowed.startswith('https://'))
        return response
    return app

app = create_app()
