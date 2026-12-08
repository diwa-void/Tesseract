"""Unit tests for the pure parts of backend/colab_server.py.

Runs without a GPU, torch, or a model, from the repository root:

    python -m unittest discover -s tests -p "test_*.py" -v
"""

import base64
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

# Must be set before importing the server: no model load, no cell startup.
os.environ["TESSERACT_SKIP_LOAD"] = "1"
os.environ["TESSERACT_FAKE_MODEL"] = "1"
os.environ.pop("TESSERACT_TOKEN", None)

import colab_server as srv  # noqa: E402  (from backend/)


DDG_HTML = """
<div class="result results_links results_links_deep web-result">
  <h2 class="result__title">
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fx%3D1&amp;rut=abc">
      First <b>result</b>
    </a>
  </h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa">Snippet one.</a>
  <h2 class="result__title">
    <a class="result__a" href="https://www.second.org/page">Second result</a>
  </h2>
  <a class="result__snippet">Snippet two.</a>
  <a class="result__a" href="/internal/relative">Relative should be dropped</a>
</div>
"""


class SearchParsingTests(unittest.TestCase):
    def test_parse_anchors_extracts_titles_urls_snippets(self):
        results = srv._parse_anchors(DDG_HTML, "result__a", 5)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].title, "First result")
        self.assertEqual(results[0].url, "https://example.com/a?x=1")
        self.assertEqual(results[0].domain, "example.com")
        self.assertEqual(results[0].snippet, "Snippet one.")
        self.assertEqual(results[1].domain, "second.org")
        self.assertEqual(results[1].snippet, "Snippet two.")

    def test_parse_anchors_respects_limit(self):
        self.assertEqual(len(srv._parse_anchors(DDG_HTML, "result__a", 1)), 1)

    def test_parse_anchors_ignores_unknown_class(self):
        self.assertEqual(srv._parse_anchors(DDG_HTML, "result__missing", 5), [])

    def test_unwrap_ddg_link(self):
        self.assertEqual(
            srv._unwrap_ddg_link("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fa.io%2Fb"),
            "https://a.io/b",
        )
        self.assertEqual(srv._unwrap_ddg_link("https://a.io/b"), "https://a.io/b")


BING_TARGET = "https://example.com/a?x=1"
BING_TOKEN = "a1" + base64.urlsafe_b64encode(BING_TARGET.encode()).decode().rstrip("=")
BING_HTML = f"""
<ol id="b_results">
<li class="b_algo" data-id iid=SERP.1>
  <h2><a target="_blank" href="https://www.bing.com/ck/a?!&amp;&amp;p=abc&amp;u={BING_TOKEN}&amp;ntb=1">First <strong>result</strong></a></h2>
  <div class="b_caption"><p class="b_lineclamp2">Snippet <b>one</b>.</p></div>
</li>
<li class="b_algo" data-id iid=SERP.2>
  <h2><a href="https://www.second.org/page">Second result</a></h2>
  <p>Snippet two.</p>
</li>
</ol>
"""


class BingParsingTests(unittest.TestCase):
    def test_decodes_redirect_and_snippet(self):
        results = srv._parse_bing(BING_HTML, 5)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].title, "First result")
        self.assertEqual(results[0].url, "https://example.com/a?x=1")
        self.assertEqual(results[0].snippet, "Snippet one.")
        self.assertEqual(results[0].domain, "example.com")
        self.assertEqual(results[1].url, "https://www.second.org/page")
        self.assertEqual(results[1].snippet, "Snippet two.")
        self.assertEqual(results[1].domain, "second.org")

    def test_respects_limit(self):
        self.assertEqual(len(srv._parse_bing(BING_HTML, 1)), 1)

    def test_plain_links_pass_through(self):
        self.assertEqual(srv._unwrap_bing_link("https://a.io/b"), "https://a.io/b")


class StackExchangeParsingTests(unittest.TestCase):
    def test_parse_items(self):
        results = srv._parse_stackexchange({"items": [
            {"title": "How does a &quot;hash table&quot; work?",
             "link": "https://stackoverflow.com/questions/1/x",
             "tags": ["hash", "data-structures"], "score": 554},
            {"title": "", "link": "https://stackoverflow.com/questions/2/y", "tags": []},
        ]}, 5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, 'How does a "hash table" work?')
        self.assertEqual(results[0].domain, "stackoverflow.com")
        self.assertIn("554 votes", results[0].snippet)

    def test_general_web_comes_before_wikipedia(self):
        names = [name for name, _ in srv.SEARCH_PROVIDERS]
        self.assertIn("stackoverflow", names)
        self.assertLess(names.index("bing"), names.index("wikipedia"))


class ShouldSearchTests(unittest.TestCase):
    def test_time_sensitive_question_searches(self):
        self.assertTrue(srv.should_search("What is the latest Python release?"))

    def test_plain_question_searches(self):
        self.assertTrue(srv.should_search("How do I make sourdough rise faster?"))

    def test_short_message_does_not_search(self):
        self.assertFalse(srv.should_search("hi"))
        self.assertFalse(srv.should_search("thanks!"))

    def test_code_does_not_search(self):
        self.assertFalse(srv.should_search("Why does this fail? ```python\nprint(1/0)\n```"))

    def test_greeting_does_not_search(self):
        self.assertFalse(srv.should_search("hello there, what is up?"))


class PromptTests(unittest.TestCase):
    def test_budget_keeps_newest_turns(self):
        msgs = [{"role": "user", "content": "x" * 4000},
                {"role": "assistant", "content": "y" * 4000},
                {"role": "user", "content": "final question"}]
        kept = srv.budget_messages(msgs, max_chars=4000)
        self.assertEqual(kept[-1]["content"], "final question")
        self.assertLess(len(kept), len(msgs))

    def test_budget_keeps_final_message_even_when_huge(self):
        kept = srv.budget_messages([{"role": "user", "content": "z" * 9000}], max_chars=1000)
        self.assertEqual(len(kept), 1)

    def test_long_message_is_truncated(self):
        cleaned = srv._clean_messages([srv.ChatMessage(role="user", content="a" * 9000)])
        self.assertEqual(len(cleaned[0]["content"]), srv.MAX_MESSAGE_CHARS)

    def test_image_lands_on_last_user_turn(self):
        payload = srv.build_chat_messages(
            [srv.ChatMessage(role="user", content="first"),
             srv.ChatMessage(role="assistant", content="answer"),
             srv.ChatMessage(role="user", content="and now?")],
            image=object(),
        )
        self.assertEqual(payload[0]["role"], "system")
        blocks = payload[-1]["content"]
        self.assertIsInstance(blocks, list)
        self.assertEqual(blocks[0]["type"], "image")
        self.assertEqual(blocks[1]["text"], "and now?")
        self.assertIsInstance(payload[1]["content"], str)

    def test_no_image_keeps_plain_strings(self):
        payload = srv.build_chat_messages([srv.ChatMessage(role="user", content="hi")], image=None)
        self.assertTrue(all(isinstance(m["content"], str) for m in payload))

    def test_empty_history_falls_back(self):
        payload = srv.build_chat_messages([], image=None)
        self.assertEqual(payload[-1]["content"], "Hello.")

    def test_plain_messages_collapses_image_blocks(self):
        payload = [{"role": "user", "content": [
            {"type": "image", "image": object()},
            {"type": "text", "text": "what is this"},
        ]}]
        self.assertEqual(srv.plain_messages(payload)[0]["content"], "what is this")

    def test_grounding_block_shape(self):
        source = srv.SearchResult(title="T", url="https://e.com", snippet="S", domain="e.com")
        grounded = srv.ground_with_sources("question", [source])
        self.assertIn("--- Web search results ---", grounded)
        self.assertIn("[1] T (e.com)", grounded)
        self.assertIn("--- end of results ---", grounded)


SOURCE = srv.SearchResult(title="T", url="https://e.com", snippet="S", domain="e.com")


def _collect(messages, **kwargs):
    """Run the streaming generator and capture the payload the model was given."""
    seen = {}

    def fake_reply(payload, image, max_new_tokens):
        seen["payload"] = payload
        yield "ok "

    request = srv.ChatRequest(
        messages=[srv.ChatMessage(**m) for m in messages],
        search=kwargs.pop("search", False),
    )
    with mock.patch.object(srv.ENGINE, "reply", fake_reply), \
         mock.patch.object(srv, "web_search", lambda q, limit=4: ("fake", [SOURCE])):
        events = list(srv._reply_stream(request))
    return events, seen.get("payload", [])


class StreamTests(unittest.TestCase):
    def test_grounding_lands_on_the_user_turn(self):
        events, payload = _collect(
            [{"role": "user", "content": "What is the latest Python release?"}], search=True
        )
        self.assertIn("--- Web search results ---", payload[-1]["content"])
        self.assertEqual(events[-1]["type"], "done")
        self.assertTrue(events[-1]["complete"])

    def test_grounding_never_rewrites_the_last_message_when_it_is_the_assistant(self):
        events, payload = _collect(
            [{"role": "user", "content": "What is the latest Python release?"},
             {"role": "assistant", "content": "I am not sure."}],
            search=True,
        )
        self.assertEqual(payload[-1]["role"], "assistant")
        self.assertEqual(payload[-1]["content"], "I am not sure.")
        self.assertIn("--- Web search results ---", payload[1]["content"])
        self.assertEqual(events[-1]["type"], "done")

    def test_empty_generation_is_an_error_not_a_finished_answer(self):
        with mock.patch.object(srv.ENGINE, "reply", lambda *a, **k: iter(())), \
             mock.patch.object(srv, "web_search", lambda q, limit=4: ("fake", [SOURCE])):
            events = list(srv._reply_stream(srv.ChatRequest(
                messages=[srv.ChatMessage(role="user", content="hello there")], search=False,
            )))
        self.assertEqual(events[-1]["type"], "error")
        self.assertNotIn("done", [e["type"] for e in events])

    def test_failed_generation_emits_an_error_event(self):
        def boom(payload, image, max_new_tokens):
            raise RuntimeError("generation failed")
            yield  # pragma: no cover

        with mock.patch.object(srv.ENGINE, "reply", boom), \
             mock.patch.object(srv, "web_search", lambda q, limit=4: ("fake", [SOURCE])):
            events = list(srv._reply_stream(srv.ChatRequest(
                messages=[srv.ChatMessage(role="user", content="hello there")], search=False,
            )))
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("generation failed", events[-1]["message"])


class StopTests(unittest.TestCase):
    def test_abort_ends_the_stream_and_waits_for_the_model_thread(self):
        engine = srv._Engine()
        calls = []

        class FakeStreamer:
            def end(self):
                calls.append("end")

        class FakeThread:
            def join(self, timeout=None):
                calls.append(("join", timeout))

        engine._streamer_obj = FakeStreamer()
        engine._thread = FakeThread()
        engine.abort()
        self.assertTrue(engine._stop.is_set())
        self.assertEqual(calls, ["end", ("join", None)])
        self.assertIsNone(engine._thread)
        self.assertIsNone(engine._streamer_obj)

    def test_the_model_slot_is_only_free_after_the_thread_ends(self):
        engine = srv._Engine()
        engine._busy.acquire()
        self.assertFalse(engine._busy.acquire(blocking=False))
        finishing = threading.Event()
        done = threading.Event()

        def model_thread():
            finishing.wait(2)
            engine._busy.release()
            done.set()

        threading.Thread(target=model_thread, daemon=True).start()
        self.assertFalse(done.wait(0.1))
        finishing.set()
        self.assertTrue(done.wait(2))
        self.assertTrue(engine._busy.acquire(blocking=False))


if __name__ == "__main__":
    unittest.main()


class RelevanceGateTests(unittest.TestCase):
    """A provider that answers with a trending page must not win."""

    @staticmethod
    def _result(title, snippet="", url="https://example.com/page"):
        return srv.SearchResult(title=title, url=url, snippet=snippet, domain="example.com")

    def test_drops_results_that_share_nothing_with_the_query(self):
        junk = [self._result("Komik Ibu Dan Anak", "unduh pdf gratis")]
        self.assertEqual(srv.only_relevant(junk, "who won the 2026 fifa world cup"), [])

    def test_keeps_results_that_match_the_query(self):
        good = [self._result("2026 FIFA World Cup", "The 2026 FIFA World Cup final is scheduled for July.")]
        self.assertEqual(len(srv.only_relevant(good, "who won the 2026 fifa world cup")), 1)

    def test_keeps_stackoverflow_style_code_hits(self):
        hit = [self._result(
            "IndexError: list index out of range",
            "Stack Overflow · 42 votes · python, list",
            "https://stackoverflow.com/questions/1",
        )]
        self.assertEqual(len(srv.only_relevant(hit, "how to fix python list index out of range")), 1)

    def test_keeps_everything_when_the_query_has_no_content_words(self):
        rows = [self._result("Anything"), self._result("Something else")]
        self.assertEqual(len(srv.only_relevant(rows, "the of and what")), 2)

    def test_empty_input_stays_empty(self):
        self.assertEqual(srv.only_relevant([], "who won the world cup"), [])

    def test_query_terms_ignore_function_words(self):
        self.assertEqual(srv._query_terms("who won the 2026 fifa world cup"),
                         {"won", "2026", "fifa", "world", "cup"})


class ProviderFallbackTests(unittest.TestCase):
    def test_unrelated_results_fall_through_to_the_next_provider(self):
        junk = [srv.SearchResult(title="Komik Ibu Dan Anak", url="https://scribd.com/a",
                                 snippet="unduh pdf", domain="scribd.com")]
        good = [srv.SearchResult(title="2026 FIFA World Cup", url="https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
                                 snippet="The 2026 FIFA World Cup is the 23rd edition.", domain="en.wikipedia.org")]
        calls = []

        def fake_junk(query, limit):
            calls.append("junk")
            return list(junk)

        def fake_good(query, limit):
            calls.append("good")
            return list(good)

        with mock.patch.object(srv, "SEARCH_PROVIDERS", (("junk", fake_junk), ("good", fake_good))):
            with mock.patch.object(srv, "_SEARCH_CACHE", {}):
                name, results = srv.web_search("who won the 2026 fifa world cup", 3)

        self.assertEqual(name, "good")
        self.assertEqual(calls, ["junk", "good"])
        self.assertEqual(len(results), 1)

    def test_every_provider_unrelated_falls_back_to_the_best_unfiltered_set(self):
        weak = [srv.SearchResult(title="World Cup roundup", url="https://a.example/1",
                                 snippet="a quiet week", domain="a.example")]
        closer = [srv.SearchResult(title="FIFA World Cup 2026", url="https://b.example/1",
                                   snippet="the 2026 fifa final", domain="b.example")]

        def fake_weak(query, limit):
            return list(weak)

        def fake_closer(query, limit):
            return list(closer)

        with mock.patch.object(srv, "SEARCH_PROVIDERS", (("weak", fake_weak), ("closer", fake_closer))):
            with mock.patch.object(srv, "_SEARCH_CACHE", {}):
                name, results = srv.web_search("who won the 2026 fifa world cup", 3)

        # Nothing cleared the gate, so the closest provider wins instead of 502.
        self.assertEqual(name, "closer")
        self.assertEqual([r.title for r in results], ["FIFA World Cup 2026"])

    def test_the_fallback_ranks_results_best_first(self):
        rows = [
            srv.SearchResult(title="Unrelated page", url="https://x.example/1", snippet="nothing", domain="x.example"),
            srv.SearchResult(title="2026 FIFA World Cup", url="https://y.example/2", snippet="final", domain="y.example"),
        ]

        with mock.patch.object(srv, "SEARCH_PROVIDERS", (("junk", lambda q, l: list(rows)),)):
            with mock.patch.object(srv, "_SEARCH_CACHE", {}):
                _, results = srv.web_search("who won the 2026 fifa world cup", 3)

        self.assertEqual(results[0].title, "2026 FIFA World Cup")

    def test_no_results_anywhere_still_raises_502(self):
        with mock.patch.object(srv, "SEARCH_PROVIDERS", (("empty", lambda q, l: []),)):
            with mock.patch.object(srv, "_SEARCH_CACHE", {}):
                from fastapi import HTTPException
                with self.assertRaises(HTTPException) as ctx:
                    srv.web_search("who won the 2026 fifa world cup", 3)
        self.assertEqual(ctx.exception.status_code, 502)


class _FakeTensor:
    def __init__(self, data):
        self.data = data
        self.device = None

    def is_floating_point(self):
        return False

    def to(self, device=None, dtype=None):
        self.device = device
        return self


class _FakeProcessor:
    """Records how the vision turn was tokenised."""

    def __init__(self, fail_with=None):
        self.fail_with = fail_with
        self.calls = []
        self.tokenizer = object()

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(("template", bool(kwargs.get("tokenize", True))))
        if kwargs.get("tokenize", True):
            return {"input_ids": _FakeTensor([1, 2, 3])}
        if self.fail_with:
            raise self.fail_with
        return "rendered prompt <image>"

    def __call__(self, **kwargs):
        self.calls.append(("call", sorted(kwargs)))
        return {"input_ids": _FakeTensor([1, 2]), "pixel_values": _FakeTensor([0.5])}


class VisionInputTests(unittest.TestCase):
    """The image turn must reach the processor the documented SmolVLM2 way."""

    def _engine(self, processor):
        engine = srv._Engine()
        engine.processor = processor
        engine.vlm = object()
        engine.device = "cpu"
        engine.dtype = None
        return engine

    def _payload(self):
        return [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "image", "image": object()},
                                         {"type": "text", "text": "what is this?"}]},
        ]

    def test_image_goes_in_as_an_explicit_images_list(self):
        processor = _FakeProcessor()
        inputs = self._engine(processor)._vision_inputs(self._payload(), image=object())

        self.assertEqual(processor.calls[0], ("template", False))
        self.assertEqual(processor.calls[1], ("call", ["images", "return_dict", "return_tensors", "text"]))
        self.assertIn("input_ids", inputs)
        self.assertEqual(inputs["input_ids"].device, "cpu")

    def test_a_processor_that_rejects_images_falls_back_to_the_template(self):
        processor = _FakeProcessor(fail_with=TypeError("string indices must be integers, not 'str'"))
        inputs = self._engine(processor)._vision_inputs(self._payload(), image=object())

        self.assertEqual(processor.calls, [("template", False), ("template", True)])
        self.assertIn("input_ids", inputs)

    def test_a_text_turn_uses_the_plain_template(self):
        processor = _FakeProcessor()
        self._engine(processor)._vision_inputs(self._payload(), image=None)
        self.assertEqual(processor.calls, [("template", True)])


class ImagePayloadTests(unittest.TestCase):
    def test_the_picture_rides_on_the_newest_user_turn(self):
        messages = [
            srv.ChatMessage(role="user", content="first"),
            srv.ChatMessage(role="assistant", content="sure"),
            srv.ChatMessage(role="user", content="what is this?"),
        ]
        payload = srv.build_chat_messages(messages, image="PIL")
        with_image = [m for m in payload if isinstance(m["content"], list)]

        self.assertEqual(len(with_image), 1)
        self.assertEqual(payload[-1]["role"], "user")
        self.assertEqual(with_image[0]["content"][0]["type"], "image")
        self.assertEqual(with_image[0]["content"][1]["text"], "what is this?")

    def test_earlier_turns_stay_plain_strings(self):
        messages = [
            srv.ChatMessage(role="user", content="first"),
            srv.ChatMessage(role="user", content="what is this?"),
        ]
        payload = srv.build_chat_messages(messages, image="PIL")
        self.assertIsInstance(payload[1]["content"], str)


class EmbedTests(unittest.TestCase):
    """The /embed route with the stand-in embedder (TESSERACT_FAKE_MODEL=1)."""

    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(srv.app)

    def test_health_names_the_embedding_model(self):
        self.assertEqual(self.client.get("/health").json()["embeddings"], "fake-embed")

    def test_it_returns_one_unit_vector_per_text(self):
        res = self.client.post("/embed", json={"texts": ["alpha beta", "gamma delta"]})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["model"], "fake-embed")
        self.assertEqual(body["dim"], srv.EMBEDDER.dim)
        self.assertEqual(len(body["vectors"]), 2)
        for vector in body["vectors"]:
            self.assertEqual(len(vector), body["dim"])
            self.assertAlmostEqual(sum(v * v for v in vector) ** 0.5, 1.0, places=6)

    def test_embedding_is_stable_and_depends_on_the_text(self):
        first = self.client.post("/embed", json={"texts": ["same words"]}).json()["vectors"]
        again = self.client.post("/embed", json={"texts": ["same words"]}).json()["vectors"]
        other = self.client.post("/embed", json={"texts": ["different words"]}).json()["vectors"]
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test_an_empty_text_is_rejected(self):
        res = self.client.post("/embed", json={"texts": ["ok", "   "]})
        self.assertEqual(res.status_code, 422)

    def test_an_empty_request_is_rejected(self):
        self.assertEqual(self.client.post("/embed", json={"texts": []}).status_code, 422)

    def test_too_many_texts_are_rejected(self):
        texts = ["x"] * (srv.EMBED_MAX_TEXTS + 1)
        self.assertEqual(self.client.post("/embed", json={"texts": texts}).status_code, 422)

    def test_a_text_over_the_limit_is_rejected(self):
        texts = ["a" * (srv.EMBED_MAX_CHARS + 1)]
        self.assertEqual(self.client.post("/embed", json={"texts": texts}).status_code, 413)

    def test_a_request_over_the_total_limit_is_rejected(self):
        texts = ["a" * srv.EMBED_MAX_CHARS] * (srv.EMBED_MAX_TOTAL // srv.EMBED_MAX_CHARS + 1)
        self.assertEqual(self.client.post("/embed", json={"texts": texts}).status_code, 413)

    def test_the_access_token_gates_the_route(self):
        with mock.patch.object(srv, "TOKEN", "s3cret"):
            self.assertEqual(self.client.post("/embed", json={"texts": ["hello"]}).status_code, 401)
            allowed = self.client.post(
                "/embed", json={"texts": ["hello"]}, headers={"X-TESSERACT-Token": "s3cret"}
            )
        self.assertEqual(allowed.status_code, 200)


class _FakeHistory:
    """Stand-in for the Postgres store: records what the routes hand it."""

    def __init__(self, sessions=None, enabled=True, fail=False):
        self.enabled = enabled
        self.sessions = list(sessions or [])
        self.saved = None
        self.fail = fail

    def list_sessions(self):
        if self.fail:
            raise OSError("connection refused")
        return self.sessions

    def replace_sessions(self, sessions):
        if self.fail:
            raise OSError("connection refused")
        self.saved = sessions
        self.sessions = sessions
        return len(sessions)


class HistoryTests(unittest.TestCase):
    """GET/PUT /history against a stand-in store; no Postgres in unit tests."""

    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(srv.app)

    def _with(self, store):
        return mock.patch.object(srv, "HISTORY", store)

    def test_health_reports_whether_a_database_is_configured(self):
        with self._with(_FakeHistory(enabled=False)):
            self.assertFalse(self.client.get("/health").json()["database"])
        with self._with(_FakeHistory(enabled=True)):
            self.assertTrue(self.client.get("/health").json()["database"])

    def test_without_a_database_the_routes_say_so(self):
        with self._with(_FakeHistory(enabled=False)):
            self.assertEqual(self.client.get("/history").status_code, 503)
            body = self.client.put("/history", json={"sessions": []})
        self.assertEqual(body.status_code, 503)
        self.assertIn("TESSERACT_DATABASE_URL", body.json()["detail"])

    def test_get_returns_the_stored_threads(self):
        stored = [{"id": "b", "updatedAt": 2}, {"id": "a", "updatedAt": 1}]
        with self._with(_FakeHistory(stored)):
            body = self.client.get("/history").json()
        self.assertEqual(body["sessions"], stored)
        self.assertTrue(body["database"])

    def test_put_passes_threads_through_without_reshaping(self):
        sess = {
            "id": "thread_1",
            "title": "Water",
            "updatedAt": 5,
            "messages": [{"role": "user", "content": "hi"}],
            "sources": [{"title": "page"}],
        }
        store = _FakeHistory()
        with self._with(store):
            res = self.client.put("/history", json={"sessions": [sess]})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["saved"], 1)
        self.assertEqual(store.saved, [sess])   # unknown keys survive the round trip

    def test_put_rejects_a_thread_without_an_id(self):
        with self._with(_FakeHistory()):
            res = self.client.put("/history", json={"sessions": [{"title": "no id"}]})
        self.assertEqual(res.status_code, 422)

    def test_put_rejects_too_many_threads(self):
        sessions = [{"id": f"t{i}", "updatedAt": i} for i in range(srv.HISTORY_MAX_SESSIONS + 1)]
        with self._with(_FakeHistory()):
            res = self.client.put("/history", json={"sessions": sessions})
        self.assertEqual(res.status_code, 413)

    def test_put_rejects_a_save_over_the_size_limit(self):
        big = "x" * (srv.HISTORY_MAX_BYTES // 2 + 1024)
        sessions = [
            {"id": "a", "updatedAt": 1, "messages": [{"content": big}]},
            {"id": "b", "updatedAt": 2, "messages": [{"content": big}]},
        ]
        with self._with(_FakeHistory()):
            res = self.client.put("/history", json={"sessions": sessions})
        self.assertEqual(res.status_code, 413)

    def test_a_dead_database_is_a_503_not_a_crash(self):
        with self._with(_FakeHistory(fail=True)):
            self.assertEqual(self.client.get("/history").status_code, 503)
            self.assertEqual(self.client.put("/history", json={"sessions": []}).status_code, 503)

    def test_the_access_token_gates_the_routes(self):
        with mock.patch.object(srv, "TOKEN", "s3cret"), self._with(_FakeHistory()):
            self.assertEqual(self.client.get("/history").status_code, 401)
            self.assertEqual(self.client.put("/history", json={"sessions": []}).status_code, 401)
            allowed = self.client.get("/history", headers={"X-TESSERACT-Token": "s3cret"})
        self.assertEqual(allowed.status_code, 200)


class EnvFileTests(unittest.TestCase):
    """The dotenv reader must be forgiving and must not override real env vars."""

    def test_parses_quotes_comments_and_blank_lines(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as handle:
            handle.write('# comment\n\nDB="postgres://x"\nTOKEN=\'abc\'\nWEIRD=  spaced  \n')
            path = handle.name
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in ("DB", "TOKEN", "WEIRD"):
                os.environ.pop(key, None)
            srv._load_env_file(path)
            self.assertEqual(os.environ["DB"], "postgres://x")
            self.assertEqual(os.environ["TOKEN"], "abc")
            self.assertEqual(os.environ["WEIRD"], "spaced")

    def test_existing_values_win_and_a_missing_file_is_harmless(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as handle:
            handle.write("KEPT=from-file\n")
            path = handle.name
        with mock.patch.dict(os.environ, {"KEPT": "from-shell"}):
            srv._load_env_file(path)
            srv._load_env_file(path + ".missing")
            self.assertEqual(os.environ["KEPT"], "from-shell")


class FunctionUrlTests(unittest.TestCase):
    def test_no_suffix_means_no_url(self):
        with mock.patch.object(srv, "FUNCTION_SUFFIX", ""), mock.patch.object(srv, "BRANCH_ID", "br-1"):
            self.assertEqual(srv.function_url("hello"), "")

    def test_builds_the_branch_function_url(self):
        with mock.patch.object(srv, "FUNCTION_SUFFIX", "compute.c-9.us-east-2.aws.neon.tech"), mock.patch.object(
            srv, "BRANCH_ID", "br-odd-meadow"
        ):
            self.assertEqual(
                srv.function_url("hello"),
                "https://br-odd-meadow-hello.compute.c-9.us-east-2.aws.neon.tech/",
            )


class NeonServiceRouteTests(unittest.TestCase):
    """The Neon service routes with nothing configured (the default unit-test env)."""

    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(srv.app)

    def test_services_lists_every_service_without_secrets(self):
        body = self.client.get("/services").json()
        self.assertEqual(
            set(body),
            {"postgres", "accounts", "storage", "functions", "ai_gateway", "auth", "realtime"},
        )
        for entry in body.values():
            self.assertNotIn("secret", str(entry).lower())
            self.assertNotIn("token", str(entry).lower())

    def test_storage_routes_say_503_when_unconfigured(self):
        with mock.patch.object(srv, "STORAGE_READY", False):
            self.assertEqual(self.client.get("/storage/files").status_code, 503)
            self.assertEqual(
                self.client.post("/storage/upload", json={"name": "a.txt", "content_base64": "aGk="}).status_code,
                503,
            )

    def test_upload_rejects_bad_base64(self):
        with mock.patch.object(srv, "STORAGE_READY", True), mock.patch.object(srv, "_s3"):
            res = self.client.post("/storage/upload", json={"name": "a.txt", "content_base64": "not base64!"})
        self.assertEqual(res.status_code, 422)

    def test_upload_stores_the_bytes_under_a_safe_key(self):
        client = mock.MagicMock()
        with mock.patch.object(srv, "STORAGE_READY", True), mock.patch.object(srv, "_s3", return_value=client), mock.patch.object(
            srv, "S3_BUCKET", "uploads"
        ):
            res = self.client.post(
                "/storage/upload",
                json={"name": "../my notes/ü.txt", "content_base64": "aGk="},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"bucket": "uploads", "key": "my-notes/-.txt", "bytes": 2})
        kwargs = client.put_object.call_args.kwargs
        self.assertEqual(kwargs["Bucket"], "uploads")
        self.assertEqual(kwargs["Body"], b"hi")

    def test_ai_gateway_says_503_when_unconfigured(self):
        with mock.patch.object(srv, "AI_GATEWAY_READY", False):
            self.assertEqual(self.client.post("/ai/generate", json={"prompt": "hi"}).status_code, 503)

    def test_functions_say_503_without_a_host_suffix(self):
        with mock.patch.object(srv, "FUNCTION_SUFFIX", ""):
            self.assertEqual(self.client.post("/functions/hello").status_code, 503)

    def test_the_access_token_gates_the_service_routes(self):
        with mock.patch.object(srv, "TOKEN", "s3cret"), mock.patch.object(srv, "FUNCTION_SUFFIX", ""):
            self.assertEqual(self.client.post("/functions/hello").status_code, 401)
            self.assertEqual(self.client.post("/ai/generate", json={"prompt": "hi"}).status_code, 401)
        self.assertEqual(self.client.get("/services").status_code, 200)


class HistoryStoreTests(unittest.TestCase):
    """The Postgres store's own behaviour, with psycopg replaced by a recorder."""

    class _Conn:
        def __init__(self):
            self.calls = []
            self.rows = []

        def execute(self, sql, params=None):
            self.calls.append((" ".join(sql.split()), params))
            return self

        def fetchall(self):
            return [(payload,) for payload in self.rows]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def test_a_store_without_a_url_is_disabled(self):
        self.assertFalse(srv._HistoryStore("").enabled)
        self.assertTrue(srv._HistoryStore("postgresql://x/y").enabled)

    def test_replace_upserts_then_deletes_what_is_gone(self):
        conn = self._Conn()
        store = srv._HistoryStore("postgresql://x/y")
        with mock.patch.object(store, "_connect", return_value=conn):
            saved = store.replace_sessions(
                [{"id": "a", "title": "One", "updatedAt": 11}, {"id": "b"}]
            )
        self.assertEqual(saved, 2)
        sql = [call[0] for call in conn.calls]
        self.assertIn("CREATE TABLE IF NOT EXISTS", sql[0])
        inserts = [c for c in conn.calls if c[0].startswith("INSERT INTO")]
        self.assertEqual([c[1][:3] for c in inserts], [("a", "One", 11), ("b", "", 0)])
        self.assertIn("ON CONFLICT (id) DO UPDATE", inserts[0][0])
        self.assertEqual(conn.calls[-1][1], (["a", "b"],))

    def test_list_returns_payloads_in_query_order(self):
        conn = self._Conn()
        conn.rows = [{"id": "b"}, {"id": "a"}]
        store = srv._HistoryStore("postgresql://x/y")
        with mock.patch.object(store, "_connect", return_value=conn):
            self.assertEqual(store.list_sessions(), conn.rows)
        self.assertIn("ORDER BY updated_at DESC", conn.calls[-1][0])


class _FakeAccounts:
    """Stand-in for the account store: accounts, tokens and scoped threads."""

    def __init__(self, enabled=True, fail=False):
        self.enabled = enabled
        self.fail = fail
        self.rows = {}       # lower username -> {id, username, password}
        self.tokens = {}     # token -> account id
        self.sessions = {}   # account id -> list of threads
        self._next = 0

    def _maybe_fail(self):
        if self.fail:
            raise OSError("connection refused")

    def create(self, username, password):
        self._maybe_fail()
        if username.lower() in self.rows:
            raise srv._UsernameTaken()
        self._next += 1
        row = {"id": f"acct_{self._next}", "username": username, "password": password}
        self.rows[username.lower()] = row
        return {"id": row["id"], "username": row["username"]}

    def authenticate(self, username, password):
        self._maybe_fail()
        row = self.rows.get(username.lower())
        if not row or row["password"] != password:
            return None
        return {"id": row["id"], "username": row["username"]}

    def issue_token(self, account_id):
        token = f"token_{len(self.tokens) + 1}"
        self.tokens[token] = account_id
        return token

    def account_for_token(self, token):
        self._maybe_fail()
        account_id = self.tokens.get(token)
        for row in self.rows.values():
            if row["id"] == account_id:
                return {"id": row["id"], "username": row["username"]}
        return None

    def revoke_token(self, token):
        self.tokens.pop(token, None)

    def list_sessions(self, account_id):
        self._maybe_fail()
        return list(self.sessions.get(account_id, []))

    def replace_sessions(self, account_id, sessions):
        self._maybe_fail()
        self.sessions[account_id] = list(sessions)
        return len(sessions)


class AccountStoreTests(unittest.TestCase):
    """Hashing, tokens and the SQL the account store writes."""

    class _Conn:
        def __init__(self):
            self.calls = []
            self.row = None

        def execute(self, sql, params=None):
            self.calls.append((" ".join(sql.split()), params))
            return self

        def fetchone(self):
            return self.row

        def fetchall(self):
            return []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def test_passwords_are_salted_and_verified(self):
        stored = srv._hash_password("correct horse")
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertNotIn("correct horse", stored)
        self.assertTrue(srv._verify_password("correct horse", stored))
        self.assertFalse(srv._verify_password("wrong horse", stored))
        self.assertNotEqual(stored, srv._hash_password("correct horse"))   # a fresh salt

    def test_a_broken_hash_is_simply_wrong(self):
        for stored in ("", "not-a-hash", "md5$1$a$b", "pbkdf2_sha256$x$y$z"):
            self.assertFalse(srv._verify_password("anything", stored))

    def test_tokens_are_compared_by_hash(self):
        token = "a-token-value"
        self.assertEqual(srv._token_hash(token), srv._token_hash(token))
        self.assertNotEqual(srv._token_hash(token), token)
        self.assertEqual(len(srv._token_hash(token)), 64)
        self.assertNotEqual(srv._token_hash(token), srv._token_hash(token + "x"))

    def test_a_store_without_a_url_is_disabled(self):
        self.assertFalse(srv._AccountStore("").enabled)
        self.assertTrue(srv._AccountStore("postgresql://x/y").enabled)

    def test_create_hashes_the_password_and_lowercases_the_lookup(self):
        conn = self._Conn()
        store = srv._AccountStore("postgresql://x/y")
        with mock.patch.object(store, "_connect", return_value=conn):
            account = store.create("Ada", "hunter2hunter2")
        self.assertTrue(account["id"].startswith("acct_"))
        self.assertEqual(account["username"], "Ada")
        select = [c for c in conn.calls if c[0].startswith("SELECT 1 FROM accounts")][0]
        self.assertEqual(select[1], ("ada",))
        insert = [c for c in conn.calls if c[0].startswith("INSERT INTO accounts")][0]
        self.assertEqual(insert[1][1:3], ("Ada", "ada"))
        self.assertTrue(insert[1][3].startswith("pbkdf2_sha256$"))
        self.assertNotEqual(insert[1][3], "hunter2hunter2")

    def test_a_taken_user_id_raises(self):
        conn = self._Conn()
        conn.row = (1,)
        store = srv._AccountStore("postgresql://x/y")
        with mock.patch.object(store, "_connect", return_value=conn):
            with self.assertRaises(srv._UsernameTaken):
                store.create("ada", "hunter2hunter2")

    def test_history_rows_are_keyed_by_account(self):
        conn = self._Conn()
        store = srv._AccountStore("postgresql://x/y")
        with mock.patch.object(store, "_connect", return_value=conn):
            saved = store.replace_sessions("acct_1", [{"id": "t1", "title": "Mine", "updatedAt": 5}])
        self.assertEqual(saved, 1)
        insert = [c for c in conn.calls if c[0].startswith("INSERT INTO account_sessions")][0]
        self.assertEqual(insert[1][:3], ("acct_1", "t1", "Mine"))
        self.assertIn("ON CONFLICT (account_id, id) DO UPDATE", insert[0])
        self.assertEqual(conn.calls[-1][1], ("acct_1", ["t1"]))


class AccountRouteTests(unittest.TestCase):
    """Sign up, sign in, and the per-account history."""

    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(srv.app)
        srv._LOGIN_FAILS.clear()

    def _patches(self, accounts=None, history=None):
        return (
            mock.patch.object(srv, "ACCOUNTS", accounts if accounts is not None else _FakeAccounts()),
            mock.patch.object(srv, "HISTORY", history if history is not None else _FakeHistory()),
        )

    def test_signup_returns_a_token_and_me_names_the_account(self):
        with self._patches()[0], self._patches()[1]:
            res = self.client.post(
                "/auth/signup", json={"username": "ada", "password": "hunter2hunter2"}
            )
            self.assertEqual(res.status_code, 201)
            body = res.json()
            self.assertEqual(body["account"]["username"], "ada")
            me = self.client.get(
                "/auth/me", headers={"Authorization": f"Bearer {body['token']}"}
            )
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json(), {"id": body["account"]["id"], "username": "ada"})

    def test_a_duplicate_user_id_is_a_409_ignoring_case(self):
        with self._patches()[0], self._patches()[1]:
            self.client.post("/auth/signup", json={"username": "Ada", "password": "longenough1"})
            res = self.client.post("/auth/signup", json={"username": "ada", "password": "longenough2"})
        self.assertEqual(res.status_code, 409)

    def test_bad_user_ids_and_short_passwords_are_422(self):
        with self._patches()[0], self._patches()[1]:
            bad_name = self.client.post("/auth/signup", json={"username": "a b", "password": "longenough1"})
            short = self.client.post("/auth/signup", json={"username": "ada", "password": "short"})
        self.assertEqual(bad_name.status_code, 422)
        self.assertEqual(short.status_code, 422)

    def test_login_needs_the_right_password(self):
        with self._patches()[0], self._patches()[1]:
            self.client.post("/auth/signup", json={"username": "ada", "password": "hunter2hunter2"})
            wrong = self.client.post("/auth/login", json={"username": "ada", "password": "nope-nope"})
            right = self.client.post("/auth/login", json={"username": "ada", "password": "hunter2hunter2"})
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(right.status_code, 200)
        self.assertTrue(right.json()["token"])

    def test_repeated_failures_are_throttled(self):
        with self._patches()[0], self._patches()[1]:
            for _ in range(srv.ACCOUNT_FAIL_LIMIT):
                self.client.post("/auth/login", json={"username": "ada", "password": "wrong-password"})
            res = self.client.post("/auth/login", json={"username": "ada", "password": "wrong-password"})
        self.assertEqual(res.status_code, 429)

    def test_logout_revokes_the_token(self):
        with self._patches()[0], self._patches()[1]:
            token = self.client.post(
                "/auth/signup", json={"username": "ada", "password": "hunter2hunter2"}
            ).json()["token"]
            headers = {"Authorization": f"Bearer {token}"}
            self.assertEqual(self.client.post("/auth/logout", headers=headers).status_code, 200)
            self.assertEqual(self.client.get("/auth/me", headers=headers).status_code, 401)

    def test_history_is_scoped_to_the_signed_in_account(self):
        with self._patches()[0], self._patches()[1]:
            ada = self.client.post(
                "/auth/signup", json={"username": "ada", "password": "hunter2hunter2"}
            ).json()
            bob = self.client.post(
                "/auth/signup", json={"username": "bob", "password": "hunter2hunter2"}
            ).json()
            h1 = {"Authorization": f"Bearer {ada['token']}"}
            h2 = {"Authorization": f"Bearer {bob['token']}"}
            self.client.put("/history", json={"sessions": [{"id": "t1", "title": "Ada's"}]}, headers=h1)
            self.client.put(
                "/history",
                json={"sessions": [{"id": "t1", "title": "Bob's"}, {"id": "t2"}]},
                headers=h2,
            )
            one = self.client.get("/history", headers=h1).json()
            two = self.client.get("/history", headers=h2).json()
        self.assertEqual(one["account"], "ada")
        self.assertEqual([s["title"] for s in one["sessions"]], ["Ada's"])
        self.assertEqual(len(two["sessions"]), 2)

    def test_an_invalid_token_is_a_401_not_the_guest_list(self):
        with self._patches()[0], self._patches()[1]:
            res = self.client.get("/history", headers={"Authorization": "Bearer nope"})
        self.assertEqual(res.status_code, 401)

    def test_guests_still_use_the_shared_history(self):
        history = _FakeHistory([{"id": "guest-1"}])
        with self._patches(history=history)[0], self._patches(history=history)[1]:
            body = self.client.get("/history").json()
        self.assertEqual(body["sessions"], [{"id": "guest-1"}])

    def test_a_missing_database_turns_accounts_off(self):
        with self._patches(accounts=_FakeAccounts(enabled=False))[0], self._patches()[1]:
            res = self.client.post(
                "/auth/signup", json={"username": "ada", "password": "hunter2hunter2"}
            )
        self.assertEqual(res.status_code, 503)
        self.assertIn("TESSERACT_DATABASE_URL", res.json()["detail"])
