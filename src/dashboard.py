import pandas as pd


class Dashboard:

    def __init__(self):

        self.metrics = "../reports/metrics.csv"
        self.confidence = "../confidence_scores.csv"

    def generate(self):

        metrics = pd.read_csv(self.metrics)

        confidence = pd.read_csv(self.confidence)

        avg_conf = confidence["Confidence (%)"].mean()

        cards = ""

        for _, row in metrics.iterrows():

            icon = "📊"

            if "Image" in row["Metric"]:
                icon = "📸"

            elif "Cluster" in row["Metric"]:
                icon = "📂"

            elif "Confidence" in row["Metric"]:
                icon = "🎯"

            elif "Rand" in row["Metric"]:
                icon = "🧠"

            elif "NMI" in row["Metric"]:
                icon = "📈"

            elif "Homogeneity" in row["Metric"]:
                icon = "🧩"

            elif "Completeness" in row["Metric"]:
                icon = "✅"

            cards += f"""
            <div class="card">
                <div class="icon">{icon}</div>
                <div class="metric">{row['Metric']}</div>
                <div class="value">{row['Value']}</div>
            </div>
            """

        import os

        gallery = ""

        gallery_path = "../reports/cluster_gallery"

        if os.path.exists(gallery_path):

            images = sorted(os.listdir(gallery_path))

            for image in images:

                gallery += f"""

                <div class="gallery-card">

                    <h3>{image.replace('.png','').replace('_',' ').title()}</h3>

                    <img src="cluster_gallery/{image}">

                </div>

                """

        html = f"""
        <!DOCTYPE html>

        <html>

        <head>

        <meta charset="utf-8">

        <title>Face Identity Clustering Dashboard</title>

        <style>

        *{{
        margin:0;
        padding:0;
        box-sizing:border-box;
        }}

        body{{
        font-family:Segoe UI,Arial,sans-serif;
        background:#edf2f7;
        padding:40px;
        }}

        .container{{
        max-width:1300px;
        margin:auto;
        }}

        .header{{
        background:linear-gradient(90deg,#2563eb,#1e40af);
        color:white;
        padding:35px;
        border-radius:15px;
        text-align:center;
        box-shadow:0 10px 25px rgba(0,0,0,.15);
        }}

        .header h1{{
        font-size:40px;
        margin-bottom:10px;
        }}

        .header p{{
        font-size:18px;
        opacity:.9;
        }}

        .cards{{
        display:grid;
        grid-template-columns:repeat(auto-fit,minmax(230px,1fr));
        gap:25px;
        margin-top:35px;
        }}

        .card{{
        background:white;
        padding:25px;
        border-radius:15px;
        box-shadow:0 8px 20px rgba(0,0,0,.08);
        transition:.3s;
        text-align:center;
        }}

        .card:hover{{
        transform:translateY(-8px);
        }}

        .icon{{
        font-size:42px;
        }}

        .metric{{
        margin-top:15px;
        font-size:18px;
        color:#555;
        }}

        .value{{
        margin-top:12px;
        font-size:30px;
        font-weight:bold;
        color:#2563eb;
        }}

        .confidence{{
        margin-top:40px;
        background:#10b981;
        color:white;
        padding:30px;
        border-radius:15px;
        text-align:center;
        font-size:28px;
        font-weight:bold;
        box-shadow:0 8px 20px rgba(0,0,0,.12);
        }}

        .section{{
        margin-top:50px;
        background:white;
        padding:30px;
        border-radius:15px;
        box-shadow:0 8px 20px rgba(0,0,0,.08);
        }}

        .section h2{{
        margin-bottom:20px;
        color:#1e40af;
        }}

        table{{
        width:100%;
        border-collapse:collapse;
        }}

        .gallery{{

        display:grid;

        grid-template-columns:repeat(auto-fit,minmax(380px,1fr));

        gap:30px;

        margin-top:30px;

        }}

        .gallery-card{{

        background:white;

        padding:20px;

        border-radius:15px;

        box-shadow:0 8px 20px rgba(0,0,0,.08);

        text-align:center;

        transition:.3s;

        }}

        .gallery-card:hover{{

        transform:translateY(-8px);

        }}

        .gallery-card img{{

        width:100%;

        border-radius:12px;

        box-shadow:0 8px 18px rgba(0,0,0,.15);

        }}

        .gallery-card h3{{

        margin-bottom:15px;

        color:#2563eb;

        font-size:22px;

        }}

        .pipeline{{

        font-size:22px;

        font-weight:600;

        line-height:2;

        text-align:center;

        color:#444;

        }}

        th{{
        background:#2563eb;
        color:white;
        padding:14px;
        }}

        td{{
        padding:12px;
        border-bottom:1px solid #ddd;
        text-align:center;
        }}

        .footer{{
        margin-top:50px;
        text-align:center;
        color:#666;
        font-size:15px;
        }}

        </style>

        </head>

        <body>

        <div class="container">

        <div class="header">

        <h1>Face Identity Clustering Dashboard</h1>


        </div>

        

        <div class="confidence">

        Average Confidence<br><br>

        {avg_conf:.2f}%

        </div>

        <div class="section">

        <h2>Cluster Gallery</h2>

        <div class="gallery">

        {gallery}

        </div>

        </div>



        </div>

        </body>

        </html>

        """

        with open("../reports/index.html", "w", encoding="utf-8") as f:

            f.write(html)

        print("\nDashboard Generated Successfully!")