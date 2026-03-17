const { pipeline } = require("@xenova/transformers");

let embedder = null;
let knowledgeBaseEmbeddings = [];

// ─── Init: build embeddings once at startup ───────────────────────────────────
async function initEmbeddings(knowledgeBase) {
  console.log("⏳ Loading embedding model...");

  embedder = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2"   // lightweight, fast, multilingual-friendly
  );

  for (const item of knowledgeBase) {
    // Embed: keywords + text together for richer vector
    const inputText = `${item.keywords?.join(" ") ?? ""} ${item.text}`;

    const output = await embedder(inputText, {
      pooling: "mean",
      normalize: true,
    });

    knowledgeBaseEmbeddings.push({
      ...item,
      embedding: Array.from(output.data),
    });
  }

  console.log(`✅ Embeddings ready for ${knowledgeBaseEmbeddings.length} items`);
}

// ─── Cosine Similarity ────────────────────────────────────────────────────────
function cosineSimilarity(a, b) {
  let dot = 0, magA = 0, magB = 0;

  for (let i = 0; i < a.length; i++) {
    dot  += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }

  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

// ─── Keyword Boost (hybrid layer) ────────────────────────────────────────────
function keywordBoost(query, item) {
  const q = query.toLowerCase();
  const keywords = item.keywords ?? [];
  let boost = 0;

  keywords.forEach((kw) => {
    if (q.includes(kw.toLowerCase())) boost += 0.05;
  });

  return boost;
}

// ─── Main Search Function ─────────────────────────────────────────────────────
async function searchKnowledgeBase(query) {
  if (!embedder) throw new Error("Embeddings not initialized");

  // Embed the user query
  const output = await embedder(query, {
    pooling: "mean",
    normalize: true,
  });

  const queryEmbedding = Array.from(output.data);

  // Score each KB item
  const scored = knowledgeBaseEmbeddings.map((item) => {
    const similarity  = cosineSimilarity(queryEmbedding, item.embedding);
    const boost       = keywordBoost(query, item);
    const finalScore  = similarity + boost;

    return {
      id:           item.id,
      category:     item.category,
      // ✅ Use short_answer if available to save tokens
      context:      item.short_answer ?? item.text,
      score:        finalScore,
    };
  });

  return scored
    .filter((item) => item.score > 0.35)   // drop low-relevance results
    .sort((a, b) => b.score - a.score)
    .slice(0, 3);                           // top 3 most relevant chunks only
}

module.exports = { initEmbeddings, searchKnowledgeBase };