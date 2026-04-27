from flask import Flask, render_template, request

from routes.FileLoaderRoute import fileloader_bp

app = Flask(__name__)
app.register_blueprint(fileloader_bp, url_prefix="/files")


if __name__ == "__main__":
    app.run(debug=True)
