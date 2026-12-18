document.addEventListener("DOMContentLoaded", () => {
    const uploadForm = document.getElementById("uploadForm");
    const pdfInput = document.getElementById("pdfInput");
    const uploadBtn = document.getElementById("uploadBtn");
    const uploadStatus = document.getElementById("uploadStatus");
    const documentList = document.getElementById("documentList");
    const clearDocsBtn = document.getElementById("clearDocsBtn");

    const questionForm = document.getElementById("questionForm");
    const questionInput = document.getElementById("questionInput");
    const sendBtn = document.getElementById("sendBtn");
    const chatMessages = document.getElementById("chatMessages");
    const loadingIndicator = document.getElementById("loadingIndicator");
    const clearChatBtn = document.getElementById("clearChatBtn");

    function showUploadStatus(htmlMessage, alertType) {
        uploadStatus.className = `mt-3 alert alert-${alertType} py-2 px-3 small mb-0`;
        uploadStatus.innerHTML = htmlMessage;
    }

    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text;
        return div.innerHTML;
    }

    function renderDocumentList(documents) {
        documentList.innerHTML = "";
        if (!documents || documents.length === 0) {
            documentList.innerHTML = `
                <li class="list-group-item text-muted text-center py-4">
                    No documents indexed yet. Upload a PDF to begin.
                </li>
            `;
            clearDocsBtn.disabled = true;
            return;
        }

        clearDocsBtn.disabled = false;
        documents.forEach((doc) => {
            const li = document.createElement("li");
            li.className = "list-group-item d-flex justify-content-between align-items-start";
            li.innerHTML = `
                <div class="me-2 text-break">
                    <div class="fw-medium">${escapeHtml(doc.filename)}</div>
                    <div class="text-muted">
                        ${doc.pages} page(s) &middot; ${doc.chunks} chunk(s)
                    </div>
                </div>
                <span class="badge text-bg-success">Indexed</span>
            `;
            documentList.appendChild(li);
        });
    }

    function appendMessage(role, text, options = {}) {
        const msgDiv = document.createElement("div");
        if (options.isError) {
            msgDiv.className = "message error-message";
        } else if (role === "user") {
            msgDiv.className = "message user-message";
        } else {
            msgDiv.className = "message assistant-message";
        }

        const roleLabel = role === "user" ? "You" : (options.isError ? "Error" : "Assistant");
        let html = `
            <div class="message-role">${roleLabel}</div>
            <div class="message-text">${escapeHtml(text)}</div>
        `;

        if (options.sources && options.sources.length > 0) {
            const sourceItems = options.sources
                .map((src) => {
                    const scorePct = typeof src.score === "number"
                        ? ` (Relevance: ${(src.score * 100).toFixed(0)}%)`
                        : "";
                    return `
                        <div class="source-item">
                            <div>
                                <strong>${escapeHtml(src.source)}</strong> &mdash; Page ${src.page}${scorePct}
                            </div>
                            <div class="source-snippet">${escapeHtml(src.snippet)}</div>
                        </div>
                    `;
                })
                .join("");

            html += `
                <div class="sources-box">
                    <div class="fw-semibold mb-1">Sources:</div>
                    ${sourceItems}
                </div>
            `;
        }

        if (typeof options.totalTime === "number" && options.totalTime > 0) {
            html += `
                <div class="message-meta">
                    Retrieval: ${options.retrievalTime.toFixed(2)}s &middot;
                    Generation: ${options.generationTime.toFixed(2)}s &middot;
                    Total: ${options.totalTime.toFixed(2)}s
                </div>
            `;
        }

        msgDiv.innerHTML = html;
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const files = pdfInput.files;
        if (!files || files.length === 0) {
            showUploadStatus("Please select at least one PDF file.", "warning");
            return;
        }

        const formData = new FormData();
        for (const file of files) {
            formData.append("files", file);
        }

        uploadBtn.disabled = true;
        uploadBtn.textContent = "Processing...";
        showUploadStatus("Extracting text, creating chunks, and building FAISS index...", "info");

        try {
            const response = await fetch("/upload", {
                method: "POST",
                body: formData,
            });
            const data = await response.json();

            if (!response.ok) {
                const failedDetails = (data.failed || [])
                    .map((f) => `<li><strong>${escapeHtml(f.filename)}</strong>: ${escapeHtml(f.error)}</li>`)
                    .join("");
                const detailList = failedDetails ? `<ul class="mb-0 mt-1 ps-3">${failedDetails}</ul>` : "";
                showUploadStatus(`${escapeHtml(data.error || "Upload failed.")}${detailList}`, "danger");
                return;
            }

            renderDocumentList(data.documents);

            let statusParts = [];
            if (data.processed && data.processed.length > 0) {
                const names = data.processed.map((p) => `${escapeHtml(p.filename)} (${p.chunks} chunks)`).join(", ");
                statusParts.push(
                    `<strong>Processed:</strong> ${names} in ${data.processing_time}s.`
                );
            }
            if (data.failed && data.failed.length > 0) {
                const errors = data.failed
                    .map((f) => `${escapeHtml(f.filename)}: ${escapeHtml(f.error)}`)
                    .join("; ");
                statusParts.push(`<strong>Skipped:</strong> ${errors}`);
            }

            const alertType = data.failed && data.failed.length > 0 ? "warning" : "success";
            showUploadStatus(statusParts.join("<br>"), alertType);
            pdfInput.value = "";
        } catch (err) {
            showUploadStatus(`Upload request failed: ${escapeHtml(err.message)}`, "danger");
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.textContent = "Upload & Process PDFs";
        }
    });

    clearDocsBtn.addEventListener("click", async () => {
        if (!confirm("Remove all uploaded documents and clear the vector index?")) {
            return;
        }
        clearDocsBtn.disabled = true;
        try {
            const response = await fetch("/clear", { method: "POST" });
            const data = await response.json();
            renderDocumentList(data.documents || []);
            showUploadStatus(escapeHtml(data.message || "Documents cleared."), "secondary");
        } catch (err) {
            showUploadStatus(`Failed to clear documents: ${escapeHtml(err.message)}`, "danger");
        }
    });

    questionForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const question = questionInput.value.trim();
        if (!question) {
            return;
        }

        appendMessage("user", question);
        questionInput.value = "";
        questionInput.disabled = true;
        sendBtn.disabled = true;
        loadingIndicator.classList.remove("d-none");

        try {
            const response = await fetch("/ask", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ question }),
            });
            const data = await response.json();

            if (!response.ok) {
                appendMessage("assistant", data.error || "Failed to generate an answer.", {
                    isError: true,
                });
                return;
            }

            appendMessage("assistant", data.answer, {
                sources: data.sources || [],
                retrievalTime: data.retrieval_time,
                generationTime: data.generation_time,
                totalTime: data.total_time,
            });
        } catch (err) {
            appendMessage("assistant", `Network error: ${err.message}`, {
                isError: true,
            });
        } finally {
            loadingIndicator.classList.add("d-none");
            questionInput.disabled = false;
            sendBtn.disabled = false;
            questionInput.focus();
        }
    });

    clearChatBtn.addEventListener("click", () => {
        chatMessages.innerHTML = `
            <div class="message assistant-message">
                <div class="message-role">Assistant</div>
                <div class="message-text">Chat cleared. Ask a new question about your uploaded documents.</div>
            </div>
        `;
    });
});
