const groq = require("./groqClient");

async function generateResponse(question, contextItems) {
  // Only send the context field (short_answer), not full text
  const contextText = contextItems
    .map((c, i) => `[${i + 1}] ${c.context}`)
    .join("\n");

  const response = await groq.chat.completions.create({
    model: "llama-3.3-70b-versatile",
    messages: [
      {
        role: "system",
        content: `You are a helpful assistant for Dnyanganga Education.

LANGUAGE RULES:
- Reply in the same language the user used (Hindi / English / Hinglish)

STRICT RULES:
- Answer ONLY from the provided context below
- Do NOT guess or add outside information
- If not found, say: "Please contact our counsellor for accurate information." (or Hindi equivalent)
- Keep answers short and WhatsApp-friendly`,
      },
      {
        role: "user",
        content: `Context:\n${contextText}\n\nQuestion: ${question}`,
      },
    ],
    max_tokens: 300,    // tight limit — short WhatsApp answers don't need more
    temperature: 0.2,   // very focused, less hallucination
  });

  return response.choices[0].message.content;
}

module.exports = { generateResponse };