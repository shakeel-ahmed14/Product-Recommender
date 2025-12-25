from flask import Flask, render_template, request
from recommender import recommend_products

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    results = None
    if request.method == "POST":
        query = request.form.get("query")
        results = recommend_products(query)
    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)
