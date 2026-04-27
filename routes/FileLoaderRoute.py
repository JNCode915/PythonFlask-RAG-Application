#python File that handles all the routes in the application related to file loading and processing
from flask import Blueprint, render_template, request

from service.FileProcessService import FileProcessService


fileloader_bp = Blueprint("fileloader", __name__)
rag_chain = None

# Define the home route for the fileloader blueprint
@fileloader_bp.route("/", methods=["GET"])
def home():
    return render_template("rag_index.html")

# Define the route for file upload
# This route renders the file upload page where users can enter a directory path to fetch documents

@fileloader_bp.route("/fileupload", methods=["GET"])
def file_upload():
    return render_template("fileupload.html", directory_path="", answer="")

# Define the route to process the directory path entered by the user
# This route handles the form submission from the file upload page, 
# processes the directory path, 
# and generates a response based on the success or failure of the processing

@fileloader_bp.route("/directorypath", methods=["GET", "POST"])
def process_directory_path():
    global rag_chain

    directory_path = ""
    answer = None
    status = None
    if request.method == "POST":
        directory_path = request.form.get("directory_path", "").strip()

        if directory_path:
            rag_chain = FileProcessService.process_rag_content(directory_path)
            if rag_chain is not None:
                answer = f"Directory path processed successfully: {directory_path}"
                status = "success"
            else:
                answer = "Unable to process the directory path."
                status = "error"
        else:
            answer = "Please enter a directory path."
            status = "error"

    return render_template(
        "fileupload.html",
        directory_path=directory_path,
        answer=answer,
        status=status
    )
# Define the route to show the RAG output page
# This route renders the RAG output page 
# where users can enter prompts to fetch responses based on the processed documents

@fileloader_bp.route("/ragoutput", methods=["GET","POST"])
def show_ragoutput():
    return render_template("ragoutput.html", prompt="", response="")

# Define the route to fetch RAG response based on the prompt entered by the user
# This route handles the form submission from the RAG output page,
# fetches the response from the RAG chain based on the prompt,
# and renders the RAG output page with the prompt and response  

@fileloader_bp.route("/fetchragresponse", methods=["GET","POST"])
def fetchragresponse():
    prompt = ""
    response = ""
    if request.method == "POST":
        prompt = request.form.get("prompt", "").strip()
        if not prompt:
            response = "Please enter a prompt."
        elif rag_chain is None:
            response = "Please process a directory path before asking a prompt."
        else:
            try:
                result = rag_chain.invoke({"query": prompt})
                if isinstance(result, dict):
                    response = result.get("result", "")
                else:
                    response = str(result)
            except Exception as exc:
                response = f"Unable to fetch RAG response: {exc}"

    return render_template("ragoutput.html", prompt=prompt, response=response)

