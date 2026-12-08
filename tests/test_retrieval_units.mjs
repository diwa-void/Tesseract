// Unit tests for retrieval.js (chunking, keyword scoring, vector ranking).
//
//   bun tests/test_retrieval_units.mjs        (or: node tests/test_retrieval_units.mjs)

import assert from "node:assert/strict";
import {
  CHUNK_SIZE,
  chunkText,
  cosineSimilarity,
  lexicalScores,
  rankChunks,
  tokenize
} from "../frontend/retrieval.js";

let passed = 0;
const failures = [];

function test(name, fn) {
  try {
    fn();
    passed += 1;
  } catch (err) {
    failures.push(`${name}: ${err.message}`);
  }
}

const unit = (...values) => {
  const norm = Math.hypot(...values) || 1;
  return Float32Array.from(values.map(v => v / norm));
};

// -------------------------------------------------------------------- chunking

test("a short text stays one chunk", () => {
  assert.deepEqual(chunkText("hello world"), ["hello world"]);
});

test("a long text is split into chunks that never exceed the size", () => {
  const text = Array.from({ length: 200 }, (_, i) => `line ${i} of the document.`).join("\n");
  const chunks = chunkText(text);
  assert.ok(chunks.length > 1);
  for (const chunk of chunks) assert.ok(chunk.length <= CHUNK_SIZE, `chunk of ${chunk.length} chars`);
});

test("consecutive chunks overlap so a sentence is not lost at the seam", () => {
  const chunks = chunkText("Alpha beta gamma. ".repeat(200));
  assert.ok(chunks.length >= 3);
  for (let i = 1; i < chunks.length; i += 1) {
    assert.ok(chunks[i - 1].includes(chunks[i].slice(0, 20)), `chunk ${i} does not start in chunk ${i - 1}`);
  }
});

test("chunks break at a paragraph boundary when one is near the limit", () => {
  const first = "A".repeat(700);
  const chunks = chunkText(`${first}\n\n${"B".repeat(700)}`);
  assert.equal(chunks[0], first);
  // The second chunk starts inside the overlap, so it carries the tail of A.
  assert.ok(chunks[1].endsWith("B".repeat(700)));
});

// ------------------------------------------------------------------- tokenizing

test("tokenize drops stopwords and one- and two-letter words", () => {
  assert.deepEqual(tokenize("The quick brown fox is 42x and a"), ["quick", "brown", "fox", "42x"]);
});

// -------------------------------------------------------------- keyword scoring

test("lexical scores favour the passage that shares the question's words", () => {
  const scores = lexicalScores(["cooking pasta with tomatoes", "resetting the device state"], "how do I reset state");
  assert.ok(scores[1] > scores[0], "the passage about resetting should score higher");
  assert.equal(scores[0], 0);
});

test("rare words count for more than common ones", () => {
  const scores = lexicalScores(["report report report appendix", "report zebra"], "zebra");
  assert.ok(scores[1] > scores[0]);
});

// ---------------------------------------------------------------------- cosine

test("a vector compared with itself scores 1", () => {
  assert.ok(Math.abs(cosineSimilarity([1, 2, 3], [1, 2, 3]) - 1) < 1e-9);
});

test("orthogonal vectors score 0 and opposite vectors score -1", () => {
  assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-9);
});

test("vectors that cannot be compared score 0", () => {
  assert.equal(cosineSimilarity([1, 0], [1, 0, 0]), 0);
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);
  assert.equal(cosineSimilarity(null, [1, 0]), 0);
});

// -------------------------------------------------------------------- ranking

const passages = () => [
  { di: 0, ci: 0, name: "cook.md", text: "Boil the pasta for nine minutes.", vector: unit(1, 0, 0) },
  { di: 0, ci: 1, name: "cook.md", text: "Season with salt and pepper.", vector: unit(0, 1, 0) },
  { di: 1, ci: 0, name: "faq.txt", text: "Hold the button for ten seconds to factory reset.", vector: unit(0, 0, 1) }
];

test("no documents means no context", () => {
  assert.deepEqual(rankChunks([], "anything", { budget: 100 }), { chosen: [], mode: "none" });
});

test("without embeddings the passage that shares words is chosen", () => {
  const { chosen, mode } = rankChunks(passages(), "how do I factory reset", { budget: 1000 });
  assert.equal(mode, "lexical");
  assert.deepEqual(chosen.map(c => c.name), ["faq.txt"]);
});

test("with embeddings a paraphrase finds the passage that shares no words", () => {
  const { chosen, mode } = rankChunks(passages(), "how do I wipe everything and start over", {
    budget: 1000,
    queryVector: unit(1, 0, 0) // about cooking, not about the reset
  });
  assert.equal(mode, "hybrid");
  assert.deepEqual(chosen.map(c => c.name), ["cook.md"]);
});

test("an exact keyword hit still beats a passage that is only vaguely close", () => {
  const items = [
    { di: 0, ci: 0, name: "a", text: "a passage about pasta", vector: unit(1, 0) },
    { di: 0, ci: 1, name: "b", text: "the exact term semolina", vector: unit(0, 1) }
  ];
  // A budget that admits one passage: the exact match must be the one chosen.
  const { chosen } = rankChunks(items, "semolina", { budget: 40, queryVector: unit(0.6, 0.8) });
  assert.deepEqual(chosen.map(c => c.name), ["b"]);
});

test("a passage that only mildly resembles the question is not padded in", () => {
  const items = [{ di: 0, ci: 0, name: "x", text: "unrelated prose", vector: unit(0, 1) }];
  const { chosen, mode } = rankChunks(items, "zzz qqq", { budget: 500, queryVector: unit(1, 0) });
  assert.deepEqual(chosen, []);
  assert.equal(mode, "none");
});

test("an empty match falls back to the document start only when asked", () => {
  const items = [
    { di: 0, ci: 0, name: "doc", text: "first paragraph" },
    { di: 0, ci: 1, name: "doc", text: "second paragraph" }
  ];
  assert.deepEqual(rankChunks(items, "nothing in common here", { budget: 400 }).chosen, []);

  const fallback = rankChunks(items, "nothing in common here", { budget: 400, fallback: true });
  assert.equal(fallback.mode, "fallback");
  assert.deepEqual(fallback.chosen.map(c => c.ci), [0, 1]);
});

test("chosen passages come back in document order, inside the budget", () => {
  const items = Array.from({ length: 5 }, (_, i) => ({
    di: 0,
    ci: i,
    name: "doc",
    text: `${"word ".repeat(180)}${i}`
  }));
  const { chosen } = rankChunks(items, "word", { budget: 2400 });
  const used = chosen.reduce((sum, c) => sum + c.text.length + 8, 0);
  assert.ok(used <= 2400, `used ${used} characters`);
  assert.equal(chosen.length, 2);
  assert.deepEqual(chosen.map(c => c.ci), [0, 1]);
});

test("a single passage larger than the budget is clipped to fit", () => {
  const items = [{ di: 0, ci: 0, name: "doc", text: "x".repeat(3000) }];
  const { chosen } = rankChunks(items, "xx", { budget: 500, fallback: true });
  assert.equal(chosen.length, 1);
  assert.ok(chosen[0].text.length <= 500, `clipped to ${chosen[0].text.length}`);
});

if (failures.length) {
  for (const failure of failures) console.error(`\u2717 ${failure}`);
  console.error(`\n${passed} passed, ${failures.length} failed`);
  process.exit(1);
}
console.log(`${passed} tests passed`);
