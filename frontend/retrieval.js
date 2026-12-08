// Retrieval core for attached documents: chunking, keyword scoring, cosine
// similarity and the ranking that decides which passages reach the model.
//
// Pure functions only — no DOM, no network — so the browser and
// tests/test_retrieval_units.mjs run exactly the same code.

export const CHUNK_SIZE = 900;
export const CHUNK_OVERLAP = 120;

// A passage whose cosine score with the question is below this is not a match
// on meaning alone. Embedding models sit unrelated text near 0 and a paraphrase
// well above it, so the floor keeps a vague question from dragging in noise.
export const VECTOR_FLOOR = 0.25;

// Reciprocal-rank fusion constant: the same value search engines use. It keeps
// the ordering of each signal without needing their scores to share a scale.
const RRF_K = 20;

export const STOPWORDS = new Set((
  "the and for with that this from are was were you your have has had not but can could would should what which when " +
  "where who how why does did into about than then there their them they his her she him its our out all any one two " +
  "use using used please tell give show make get let also just like more most some such only over under between each " +
  "other these those been being will shall may might must file document doc pdf attached"
).split(" "));

/** Splits text into overlapping chunks, preferring paragraph and sentence breaks. */
export function chunkText(text, size = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const chunks = [];
  let i = 0;
  while (i < text.length) {
    let end = Math.min(i + size, text.length);
    if (end < text.length) {
      const from = i + Math.floor(size * 0.6);
      const win = text.slice(from, end);
      const brk = Math.max(win.lastIndexOf("\n\n"), win.lastIndexOf("\n"), win.lastIndexOf(". "));
      if (brk > 0) end = from + brk + 1;
    }
    const piece = text.slice(i, end).trim();
    if (piece) chunks.push(piece);
    if (end >= text.length) break;
    i = Math.max(end - overlap, i + 1);
  }
  return chunks;
}

export function tokenize(value) {
  return (String(value).toLowerCase().match(/[\p{L}\p{N}_+#]{3,}/gu) || []).filter(w => !STOPWORDS.has(w));
}

/**
 * TF-IDF-style score per text: term frequency weighted by how rare the term is
 * across the corpus. Used on its own when there are no embeddings, and as one
 * of the two signals when there are.
 */
export function lexicalScores(texts, query) {
  const words = texts.map(text => {
    const counts = new Map();
    for (const word of tokenize(text)) counts.set(word, (counts.get(word) || 0) + 1);
    return counts;
  });

  const df = new Map();
  for (const counts of words) {
    for (const word of counts.keys()) df.set(word, (df.get(word) || 0) + 1);
  }

  const terms = [...new Set(tokenize(query))];
  const total = Math.max(texts.length, 1);
  return words.map(counts => {
    let score = 0;
    for (const term of terms) {
      const tf = counts.get(term);
      if (tf) score += (1 + Math.log(tf)) * Math.log(1 + total / df.get(term));
    }
    return score;
  });
}

/** Cosine similarity of two equal-length vectors; 0 when they cannot be compared. */
export function cosineSimilarity(a, b) {
  if (!a || !b || !a.length || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na === 0 || nb === 0) return 0;
  return dot / Math.sqrt(na * nb);
}

function ranksOf(scores, floor) {
  const ranked = scores.map((_, i) => i).filter(i => scores[i] >= floor);
  ranked.sort((a, b) => scores[b] - scores[a]);
  const ranks = new Array(scores.length).fill(Infinity);
  ranked.forEach((index, position) => { ranks[index] = position + 1; });
  return ranks;
}

/**
 * Reciprocal-rank fusion: meaning is weighted above words, but an exact keyword
 * hit still counts, which is what makes the mix better than either alone.
 */
export function fuseScores(lexical, vector, { vectorWeight = 2, lexicalWeight = 1, vectorFloor = VECTOR_FLOOR } = {}) {
  const lexicalRank = ranksOf(lexical, Number.MIN_VALUE);
  const vectorRank = ranksOf(vector, vectorFloor);
  return lexical.map((_, i) => {
    let score = 0;
    if (lexicalRank[i] !== Infinity) score += lexicalWeight / (RRF_K + lexicalRank[i]);
    if (vectorRank[i] !== Infinity) score += vectorWeight / (RRF_K + vectorRank[i]);
    return score;
  });
}

const clipText = (value, limit) => (value.length > limit ? `${value.slice(0, Math.max(limit - 1, 0)).trimEnd()}…` : value);

function vectorsUsable(items, queryVector) {
  if (!queryVector || !queryVector.length) return false;
  return items.every(item => item.vector && item.vector.length === queryVector.length);
}

/**
 * Picks the passages to put in the prompt.
 *
 * items: [{ text, vector?, di?, ci?, ... }] — vectors are Float32Array from the backend
 * queryVector: the question's vector, or null when the backend did not embed it
 *
 * Returns { chosen, mode } where mode is "hybrid", "lexical", "fallback" or "none".
 * Chosen passages come back in document order and clipped to the budget.
 */
export function rankChunks(items, query, { budget, queryVector = null, fallback = false, vectorFloor = VECTOR_FLOOR } = {}) {
  if (!Array.isArray(items) || !items.length) return { chosen: [], mode: "none" };
  const texts = items.map(item => item.text || "");
  const lexical = lexicalScores(texts, query);

  let scores;
  let mode;
  if (vectorsUsable(items, queryVector)) {
    const vector = items.map(item => cosineSimilarity(queryVector, item.vector));
    scores = fuseScores(lexical, vector, { vectorFloor });
    mode = "hybrid";
  } else {
    scores = lexical;
    mode = "lexical";
  }

  let order = scores.map((score, i) => i).filter(i => scores[i] > 0);
  order.sort((a, b) => scores[b] - scores[a] || a - b);

  if (!order.length) {
    if (!fallback) return { chosen: [], mode: "none" };
    order = items.map((_, i) => i);
    mode = "fallback";
  }

  const chosen = [];
  let used = 0;
  for (const index of order) {
    const text = texts[index];
    const cost = text.length + 8;
    if (used + cost > budget) {
      if (!chosen.length) {
        chosen.push({ ...items[index], text: clipText(text, Math.max(budget - 8, 0)) });
        used = budget;
      }
      continue;
    }
    chosen.push({ ...items[index], text });
    used += cost;
    if (used >= budget - 120) break;
  }

  chosen.sort((a, b) => (a.di ?? 0) - (b.di ?? 0) || (a.ci ?? 0) - (b.ci ?? 0));
  return { chosen, mode };
}
