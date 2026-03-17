const express = require("express");
require("dotenv").config();
const fs = require("fs");

const { initEmbeddings, searchKnowledgeBase } = require("./search");
const { generateResponse } = require("./ragResponse");


const app = express();
app.use(express.json());

// 📁 Load knowledge base
const knowledgeBase = JSON.parse(
    fs.readFileSync("./knowledgeBase.json", "utf-8")
);

// 🧪 Health Check
app.get("/", (req, res) => {
    res.json({ message: "Server running ✅" });
});

// 💬 Ask API
app.post("/ask", async (req, res) => {
    try {
        const { question } = req.body;

        if (!question || !question.trim()) {
            return res.status(400).json({ error: "Question is required" });
        }

        // Step 1: Semantic search
        const contextItems = await searchKnowledgeBase(question);

        // Step 2: No context found — skip API call entirely (saves tokens!)
        if (contextItems.length === 0) {
            return res.json({
                question,
                answer: "Please contact our counsellor for accurate information.",
                contextUsed: [],
            });
        }

        // Step 3: Generate response
        const answer = await generateResponse(question, contextItems);

        res.json({ question, answer, contextUsed: contextItems });

    } catch (error) {
        console.error(error);
        res.status(500).json({ error: "Something went wrong", details: error.message });
    }
});

// 🚀 Init embeddings THEN start server
const PORT = process.env.PORT || 3000;

initEmbeddings(knowledgeBase)
    .then(() => {
        app.listen(PORT, () => console.log(`🚀 Server running on port ${PORT}`));
    })
    .catch((err) => {
        console.error("Failed to initialize embeddings:", err);
        process.exit(1);
    });