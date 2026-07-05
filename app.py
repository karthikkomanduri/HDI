"""
=============================================================
HDI PREDICTOR — Flask Web Application
=============================================================
Routes:
  GET  /              → Landing page
  GET  /predict       → Prediction form
  POST /predict       → Run prediction & return result
  GET  /dashboard     → EDA plots + model metrics
  GET  /about         → About page
  GET  /export-csv    → Download prediction history as CSV
  GET  /api/history   → JSON: prediction history
  POST /clear-history → Clear session history
=============================================================
"""

import os
import sys
import csv
import io
import json
from datetime import datetime

import numpy as np
import joblib
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session, jsonify, send_file,
)

# Force UTF-8 on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# =============================================================
# APP SETUP
# =============================================================
app = Flask(__name__)
app.secret_key = 'hdi-predictor-secret-2024-xK9#mPqL'

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, 'model', 'hdi_model.pkl')
SCALER_PATH  = os.path.join(BASE_DIR, 'model', 'scaler.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'model', 'metrics.json')

# =============================================================
# LOAD MODEL AT STARTUP
# =============================================================
model   = None
scaler  = None
metrics = {}


def load_artifacts():
    global model, scaler, metrics
    try:
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        with open(METRICS_PATH) as fh:
            metrics = json.load(fh)
        print("[OK] Model, scaler and metrics loaded.")
    except Exception as exc:
        print(f"[WARN] Could not load model: {exc}")
        print("   Run  python train_model.py  first.")


load_artifacts()


# =============================================================
# HELPERS
# =============================================================

def get_category(hdi: float) -> str:
    if hdi >= 0.800:
        return 'Very High'
    elif hdi >= 0.700:
        return 'High'
    elif hdi >= 0.550:
        return 'Medium'
    return 'Low'


def category_bootstrap_class(cat: str) -> str:
    return {'Very High': 'success', 'High': 'info',
            'Medium': 'warning', 'Low': 'danger'}.get(cat, 'secondary')


def category_hex(cat: str) -> str:
    return {'Very High': '#06d6a0', 'High': '#00d4ff',
            'Medium': '#ffd166', 'Low': '#ff6b6b'}.get(cat, '#8b949e')


def get_recommendations(cat: str, le: float, mys: float, eys: float, gni: float) -> list:
    """Return context-aware recommendation strings."""
    base = {
        'Very High': [
            "🌟 Excellent human development — a model for others.",
            "📈 Continue investing in innovation, R&D, and technology.",
            "♻️ Lead on climate change and sustainable development goals.",
            "🌍 Share expertise and resources with developing nations.",
            "🏛️ Maintain strong democratic institutions and governance.",
        ],
        'High': [
            "📚 Expand higher education access and vocational training.",
            "💊 Strengthen healthcare systems especially in rural areas.",
            "💼 Create high-skilled jobs through industrial policy.",
            "🔬 Increase investment in R&D and digital infrastructure.",
            "🤝 Enhance social safety nets for vulnerable populations.",
        ],
        'Medium': [
            "🏫 Improve school enrollment rates and education quality.",
            "🏥 Significantly increase healthcare funding.",
            "💰 Implement economic growth policies to raise GNI.",
            "🌾 Modernise agriculture and improve food security.",
            "🏙️ Invest in urban infrastructure and sanitation.",
        ],
        'Low': [
            "🆘 Urgent action: prioritise basic healthcare and education.",
            "💧 Invest immediately in clean water and sanitation.",
            "📖 Launch mass literacy and primary education programs.",
            "👶 Address child mortality and maternal health as top priorities.",
            "🤝 Pursue international aid and development partnerships.",
            "🌱 Build sustainable economic foundations.",
        ],
    }.get(cat, [])

    specific = []
    if le < 60:
        specific.append("⚕️ Critical: Life expectancy is very low — urgent healthcare needed.")
    elif le < 70:
        specific.append("⚕️ Increase healthcare investment to raise life expectancy.")

    if mys < 4:
        specific.append("📖 Mean schooling critically low — primary education must be immediate priority.")
    elif mys < 7:
        specific.append("📚 Expand secondary education access and quality.")

    if gni < 2000:
        specific.append("💵 Extremely low income — economic diversification is critical.")
    elif gni < 8000:
        specific.append("📊 Boost national income through trade, industry, and entrepreneurship.")

    return base + specific


def add_to_history(entry: dict):
    """Insert a prediction record into the session list (max 20)."""
    hist = session.get('history', [])
    hist.insert(0, entry)
    session['history'] = hist[:20]
    session.modified = True


# =============================================================
# ROUTES
# =============================================================

@app.route('/')
def index():
    """Landing page."""
    stats = {}
    if metrics:
        cat_dist = metrics.get('dataset_info', {}).get('category_distribution', {})
        stats = {
            'total_countries': metrics.get('dataset_info', {}).get('total_countries', '—'),
            'best_model':      metrics.get('best_model', '—'),
            'r2_score':        metrics.get('regression_metrics', {}).get('R2', 0),
            'accuracy':        metrics.get('classification_metrics', {}).get('Accuracy', 0),
            'cat_dist':        cat_dist,
        }
    return render_template('index.html', stats=stats, model_ready=model is not None)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction form + result."""
    result    = None
    form_data = {}
    error_msg = None

    if request.method == 'POST':
        try:
            le  = float(request.form['life_expectancy'])
            mys = float(request.form['mean_schooling'])
            eys = float(request.form['expected_schooling'])
            gni = float(request.form['gni_per_capita'])
        except (ValueError, KeyError):
            error_msg = "Please enter valid numeric values in all fields."
        else:
            # Server-side range validation
            errs = []
            if not (20 <= le  <= 95):   errs.append("Life Expectancy must be 20–95 years.")
            if not (0  <= mys <= 20):   errs.append("Mean Schooling must be 0–20 years.")
            if not (0  <= eys <= 25):   errs.append("Expected Schooling must be 0–25 years.")
            if not (100 <= gni <= 200000): errs.append("GNI per Capita must be $100–$200,000.")

            if errs:
                error_msg = " | ".join(errs)
            elif model is None:
                error_msg = "Model not loaded. Run train_model.py first."
            else:
                # Prepare & predict
                gni_log   = np.log1p(gni)
                X_input   = np.array([[le, mys, eys, gni_log]])
                X_scaled  = scaler.transform(X_input)
                hdi_raw   = float(model.predict(X_scaled)[0])
                hdi_value = round(float(np.clip(hdi_raw, 0.0, 1.0)), 4)
                category  = get_category(hdi_value)

                result = {
                    'hdi_value':        hdi_value,
                    'hdi_pct':          round(hdi_value * 100, 1),
                    'category':         category,
                    'bs_class':         category_bootstrap_class(category),
                    'hex_color':        category_hex(category),
                    'recommendations':  get_recommendations(category, le, mys, eys, gni),
                    'life_expectancy':  le,
                    'mean_schooling':   mys,
                    'expected_schooling': eys,
                    'gni_per_capita':   gni,
                }

                form_data = dict(life_expectancy=le, mean_schooling=mys,
                                 expected_schooling=eys, gni_per_capita=gni)

                add_to_history({
                    'timestamp':          datetime.now().strftime('%Y-%m-%d %H:%M'),
                    'life_expectancy':    le,
                    'mean_schooling':     mys,
                    'expected_schooling': eys,
                    'gni_per_capita':     gni,
                    'hdi_value':          hdi_value,
                    'category':           category,
                    'bs_class':           category_bootstrap_class(category),
                    'hex_color':          category_hex(category),
                })

    history = session.get('history', [])
    return render_template('prediction.html',
                           result=result, form_data=form_data,
                           error_msg=error_msg, history=history,
                           model_ready=model is not None)


@app.route('/dashboard')
def dashboard():
    """EDA dashboard."""
    if not metrics:
        return render_template('dashboard.html', metrics=None,
                               plots=[], model_ready=False)

    # Discover generated plot images
    images_dir = os.path.join(BASE_DIR, 'static', 'images')
    plot_catalogue = [
        ('hdi_distribution.png',    'HDI Distribution'),
        ('category_distribution.png','Category Distribution'),
        ('correlation_heatmap.png', 'Correlation Heatmap'),
        ('scatter_plots.png',       'Feature vs HDI Scatter Plots'),
        ('boxplots.png',            'Boxplots by Category'),
        ('distributions.png',       'Feature Distributions'),
        ('feature_importance.png',  'Feature Importance'),
        ('model_comparison.png',    'Model Comparison'),
        ('confusion_matrix.png',    'Confusion Matrix'),
    ]
    available_plots = [
        {'file': fn, 'title': title}
        for fn, title in plot_catalogue
        if os.path.exists(os.path.join(images_dir, fn))
    ]

    return render_template('dashboard.html', metrics=metrics,
                           plots=available_plots, model_ready=True)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/export-csv')
def export_csv():
    """Download prediction history as CSV."""
    history = session.get('history', [])
    if not history:
        flash('No predictions to export yet.', 'warning')
        return redirect(url_for('predict'))

    fields = ['timestamp', 'life_expectancy', 'mean_schooling',
              'expected_schooling', 'gni_per_capita', 'hdi_value', 'category']
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(history)

    bytes_buf = io.BytesIO(buf.getvalue().encode('utf-8'))
    bytes_buf.seek(0)
    filename = f"hdi_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(bytes_buf, mimetype='text/csv',
                     as_attachment=True, download_name=filename)


@app.route('/api/history')
def api_history():
    """JSON endpoint: prediction history."""
    hist = session.get('history', [])
    return jsonify({'count': len(hist), 'history': hist})


@app.route('/clear-history', methods=['POST'])
def clear_history():
    session.pop('history', None)
    return jsonify({'status': 'cleared'})


# =============================================================
# ERROR HANDLERS
# =============================================================
@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', code=404,
                           message='Page Not Found',
                           description="The page you're looking for doesn't exist."), 404


@app.errorhandler(500)
def server_error(e):
    return render_template('error.html', code=500,
                           message='Internal Server Error',
                           description="Something went wrong on our end. Please try again."), 500


# =============================================================
# ENTRY POINT
# =============================================================
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
