import os
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

import config
from rag_pipeline import RAGPipeline

config.ensure_directories()

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

rag = RAGPipeline()


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    return (
        jsonify(
            {
                "error": f"Total upload size exceeds the {config.MAX_FILE_SIZE_MB} MB limit."
            }
        ),
        413,
    )


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        documents=rag.get_uploaded_documents(),
        llm_provider=rag.llm_provider,
        max_file_size_mb=config.MAX_FILE_SIZE_MB,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        top_k=config.TOP_K,
    )


@app.route("/documents", methods=["GET"])
def list_documents():
    return jsonify(
        {
            "documents": rag.get_uploaded_documents(),
            "llm_provider": rag.llm_provider,
        }
    )


@app.route("/upload", methods=["POST"])
def upload_pdfs():
    if "files" not in request.files:
        return jsonify({"error": "No files were included in the request."}), 400

    uploaded_files = request.files.getlist("files")
    if not uploaded_files or all(f.filename == "" for f in uploaded_files):
        return jsonify({"error": "Please select at least one PDF file to upload."}), 400

    saved_paths = []
    validation_errors = []

    for file in uploaded_files:
        original_name = (file.filename or "").strip()
        if not original_name:
            continue

        if not is_allowed_file(original_name):
            validation_errors.append(
                {"filename": original_name, "error": "Only .pdf files are allowed."}
            )
            continue

        safe_name = secure_filename(original_name)
        if not safe_name:
            validation_errors.append(
                {"filename": original_name, "error": "Invalid filename."}
            )
            continue

        # Check individual file size explicitly before saving
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)

        if file_size == 0:
            validation_errors.append(
                {"filename": original_name, "error": "The uploaded file is empty (0 bytes)."}
            )
            continue

        if file_size > config.MAX_CONTENT_LENGTH:
            validation_errors.append(
                {
                    "filename": original_name,
                    "error": f"File exceeds the {config.MAX_FILE_SIZE_MB} MB size limit.",
                }
            )
            continue

        dest_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
        file.save(dest_path)
        saved_paths.append(dest_path)

    if not saved_paths:
        return (
            jsonify(
                {
                    "error": "No valid PDF files could be processed.",
                    "processed": [],
                    "failed": validation_errors,
                    "documents": rag.get_uploaded_documents(),
                }
            ),
            400,
        )

    result = rag.process_pdfs(saved_paths)
    all_failed = validation_errors + result["failed"]

    # Clean up failed files from uploads directory so disk stays tidy
    failed_names = {item["filename"] for item in result["failed"]}
    for path in saved_paths:
        if os.path.basename(path) in failed_names and os.path.exists(path):
            os.remove(path)

    status_code = 200 if result["processed"] else 400
    return (
        jsonify(
            {
                "processed": result["processed"],
                "failed": all_failed,
                "total_chunks_added": result["total_chunks_added"],
                "processing_time": result["processing_time"],
                "documents": rag.get_uploaded_documents(),
            }
        ),
        status_code,
    )


@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "")

    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "Please enter a non-empty question."}), 400

    try:
        response = rag.answer_question(question)
        return jsonify(
            {
                "answer": response["answer"],
                "sources": response["sources"],
                "retrieval_time": response["retrieval_time"],
                "generation_time": response["generation_time"],
                "total_time": response["total_time"],
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        return jsonify({"error": f"Unexpected error: {str(exc)}"}), 500


@app.route("/clear", methods=["POST"])
def clear_documents():
    rag.clear_knowledge_base()
    for filename in os.listdir(app.config["UPLOAD_FOLDER"]):
        if filename == ".gitkeep":
            continue
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

    return jsonify(
        {
            "message": "All uploaded documents and vector embeddings have been cleared.",
            "documents": [],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=config.PORT, debug=config.FLASK_DEBUG)
