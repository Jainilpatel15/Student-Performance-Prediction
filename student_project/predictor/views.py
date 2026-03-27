import pickle
import json
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.shortcuts import redirect, render
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .models import StudentRecord


MODEL = None
FEATURE_COLUMNS = None


def _resolve_artifact_path(file_name):
    candidates = [
        Path(settings.BASE_DIR) / file_name,
        Path(settings.BASE_DIR) / "predictor" / file_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Required file not found: {file_name}")


def _load_model_artifacts():
    global MODEL, FEATURE_COLUMNS

    if MODEL is None:
        model_path = _resolve_artifact_path("model.pkl")
        with open(model_path, "rb") as model_file:
            MODEL = pickle.load(model_file)

    if FEATURE_COLUMNS is None:
        features_path = _resolve_artifact_path("features.pkl")
        with open(features_path, "rb") as features_file:
            FEATURE_COLUMNS = list(pickle.load(features_file))

    return MODEL, FEATURE_COLUMNS


def _load_saved_model_metrics():
    try:
        metrics_path = _resolve_artifact_path("model_metrics.json")
        with open(metrics_path, "r", encoding="utf-8") as metrics_file:
            return json.load(metrics_file)
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def _calculate_fallback_model_metrics():
    try:
        model, feature_columns = _load_model_artifacts()
        dataset_path = _resolve_artifact_path("Student_Performance.csv")
        data = pd.read_csv(dataset_path)

        if "student_id" in data.columns:
            data = data.drop("student_id", axis=1)

        target_column = "overall_score"
        if target_column not in data.columns:
            return None

        X = data.drop(target_column, axis=1)
        y = data[target_column]
        X = pd.get_dummies(X, drop_first=True)
        X = X.reindex(columns=feature_columns, fill_value=0)

        predictions = model.predict(X)

        mae_value = float(mean_absolute_error(y, predictions))
        rmse_value = float(mean_squared_error(y, predictions) ** 0.5)
        r2_value = float(r2_score(y, predictions))
        accuracy_pct = max(0.0, min(100.0, r2_value * 100.0))

        return {
            "model": "RandomForestRegressor",
            "dataset": "Student_Performance.csv",
            "samples": int(len(y)),
            "metrics": {
                "accuracy_percent": round(accuracy_pct, 2),
                "r2_score": round(r2_value, 4),
                "mae": round(mae_value, 4),
                "rmse": round(rmse_value, 4),
            },
            "notes": "Fallback metrics computed on available dataset.",
        }
    except Exception:
        return None


def _get_model_metrics_context():
    metrics_payload = _load_saved_model_metrics()
    if metrics_payload is None:
        metrics_payload = _calculate_fallback_model_metrics()

    if not metrics_payload:
        return {"model_metrics": []}

    metrics = metrics_payload.get("metrics", {})
    rows = [
        {
            "label": "Accuracy (R2%)",
            "value": metrics.get("accuracy_percent"),
            "help": "Higher is better",
        },
        {
            "label": "R2 Score",
            "value": metrics.get("r2_score"),
            "help": "Closer to 1.0 is better",
        },
        {
            "label": "MAE",
            "value": metrics.get("mae"),
            "help": "Lower is better",
        },
        {
            "label": "RMSE",
            "value": metrics.get("rmse"),
            "help": "Lower is better",
        },
    ]

    return {
        "model_name": metrics_payload.get("model", "RandomForestRegressor"),
        "model_dataset": metrics_payload.get("dataset", "Student_Performance.csv"),
        "model_samples": metrics_payload.get("samples", 0),
        "model_metrics": rows,
    }


def _set_feature(feature_map, feature_name, value):
    if feature_name in feature_map:
        feature_map[feature_name] = value


def _to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_text(value):
    if value is None:
        return ""
    return str(value).strip().lower()


def _parse_attendance(value):
    text_value = _normalize_text(value)
    mapped = {
        "low attendance": 50.0,
        "medium attendance": 75.0,
        "average attendance": 75.0,
        "high attendance": 90.0,
    }
    if text_value in mapped:
        return mapped[text_value]
    return _to_float(value, 0.0)


def _parse_usage_level(value):
    text_value = _normalize_text(value)
    mapped = {
        "low internet usage": 1,
        "medium internet usage": 2,
        "high internet usage": 3,
        "low": 1,
        "medium": 2,
        "high": 3,
    }
    if text_value in mapped:
        return mapped[text_value]
    return int(_to_float(value, 0))


def _parse_binary_flag(value, truthy_words):
    text_value = _normalize_text(value)
    if text_value in truthy_words:
        return 1
    if text_value in {"0", "no", "false", "not active", "no coaching", "pending"}:
        return 0
    return 1 if _to_float(value, 0) >= 1 else 0


def _parse_prep_level(value):
    text_value = _normalize_text(value)
    mapped = {
        "low": "1",
        "low preparation": "1",
        "easy": "1",
        "medium": "2",
        "medium preparation": "2",
        "hard": "3",
        "high": "3",
        "high preparation": "3",
    }
    if text_value in mapped:
        return mapped[text_value]
    numeric_value = int(_to_float(value, 0))
    if numeric_value in {1, 2, 3}:
        return str(numeric_value)
    return ""


def _parse_prediction_type(request):
    source_form = _normalize_text(request.POST.get("source_form"))
    if source_form in {"performance", "result"}:
        return source_form

    if request.POST.get("assignment") or request.POST.get("prep"):
        return "result"
    if request.POST.get("participation"):
        return "performance"

    return "unknown"


def _label_internet_usage(value):
    usage_level = _parse_usage_level(value)
    mapping = {
        1: "Low",
        2: "Medium",
        3: "High",
    }
    return mapping.get(usage_level, str(value or ""))


def _label_participation(value):
    is_active = _parse_binary_flag(
        value,
        {"1", "yes", "true", "active participation", "active", "completed"},
    )
    return "Active" if is_active else "Not Active"


def _label_assignment(value):
    is_done = _parse_binary_flag(
        value,
        {"1", "yes", "true", "completed", "coaching taken"},
    )
    return "Completed" if is_done else "Pending"


def _label_prep(value):
    prep_level = _parse_prep_level(value)
    mapping = {
        "1": "Low",
        "2": "Medium",
        "3": "High",
    }
    return mapping.get(prep_level, str(value or ""))


def _save_prediction_record(request, prediction_text, predicted_score=None, predicted_grade=""):
    age_value = int(_to_float(request.POST.get("age"), 0))
    sleep_hours_raw = request.POST.get("sleep_hours")
    sleep_hours_value = _to_float(sleep_hours_raw, None)

    StudentRecord.objects.create(
        user=request.user if request.user.is_authenticated else None,
        prediction_type=_parse_prediction_type(request),
        name=str(request.POST.get("name", "")).strip(),
        student_id=str(request.POST.get("student_id", "")).strip(),
        gender=str(request.POST.get("gender", "")).strip(),
        age=age_value if age_value > 0 else None,
        study_level=str(request.POST.get("study_level", "")).strip(),
        course=str(request.POST.get("course", "")).strip(),
        study_hours=_to_float(request.POST.get("study_hours"), 0.0),
        attendance=_parse_attendance(request.POST.get("attendance")),
        previous_marks=_to_float(request.POST.get("previous_marks"), 0.0),
        sleep_hours=sleep_hours_value if sleep_hours_value is not None else None,
        internet_usage=_label_internet_usage(request.POST.get("internet_usage")),
        participation=_label_participation(request.POST.get("participation")),
        assignment=_label_assignment(request.POST.get("assignment")),
        prep=_label_prep(request.POST.get("prep")),
        predicted_score=round(predicted_score, 2) if predicted_score is not None else None,
        predicted_grade=predicted_grade,
        predicted_result=prediction_text,
    )


def _build_feature_frame(request):
    _, feature_columns = _load_model_artifacts()

    row = {column: 0 for column in feature_columns}

    study_hours = _to_float(request.POST.get("study_hours"), 0.0)
    attendance = _parse_attendance(request.POST.get("attendance"))
    previous_marks = _to_float(request.POST.get("previous_marks"), 0.0)

    _set_feature(row, "study_hours", study_hours)
    _set_feature(row, "attendance_percentage", attendance)

    # Reuse previous marks as baseline for subject scores when not collected separately.
    _set_feature(row, "math_score", previous_marks)
    _set_feature(row, "science_score", previous_marks)
    _set_feature(row, "english_score", previous_marks)

    # Keep age in a realistic range instead of defaulting to zero.
    age = _to_float(request.POST.get("age"), 16)
    _set_feature(row, "age", age)

    internet_usage = request.POST.get("internet_usage")
    if internet_usage:
        usage_level = _parse_usage_level(internet_usage)
        _set_feature(row, "internet_access_yes", 1 if usage_level >= 2 else 0)

    participation_value = request.POST.get("participation", request.POST.get("assignment", "0"))
    participation_flag = _parse_binary_flag(
        participation_value,
        {"1", "yes", "true", "active participation", "active", "coaching taken", "completed"},
    )
    _set_feature(row, "extra_activities_yes", participation_flag)

    prep_level = _parse_prep_level(request.POST.get("prep"))
    if prep_level == "1":
        _set_feature(row, "study_method_notes", 1)
    elif prep_level == "2":
        _set_feature(row, "study_method_mixed", 1)
    elif prep_level == "3":
        _set_feature(row, "study_method_coaching", 1)

    return pd.DataFrame([row], columns=feature_columns)


def _score_to_grade(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    if score >= 50:
        return "E"
    return "F"

# LOGIN
def user_login(request):
    if request.user.is_authenticated:
        return redirect('home')

    if request.method == "POST":
        username = request.POST['username']
        password = request.POST['password']

        user = authenticate(request, username=username, password=password)

        if user:
            login(request, user)
            return redirect('home')
        else:
            return render(request, 'login.html', {'error': 'Invalid Credentials'})

    return render(request, 'login.html')


# REGISTER
def register(request):
    if request.method == "POST":
        username = request.POST['username']
        email = request.POST['email']
        password = request.POST['password']
        confirm_password = request.POST['confirm_password']

        if password != confirm_password:
            return render(request, 'register.html', {'error': 'Passwords do not match'})

        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {'error': 'Username already exists'})

        User.objects.create_user(username=username, email=email, password=password)
        return redirect('login')

    return render(request, 'register.html')


# DASHBOARD
@login_required(login_url='login')
def dashboard(request):
    return render(request, 'dashboard.html')


# RECORDS PAGE
@login_required(login_url='login')
def records(request):
    all_records = StudentRecord.objects.all()
    return render(request, 'records.html', {'records': all_records})


# LOGOUT
def user_logout(request):
    logout(request)
    return redirect('login')

# HOME page
@login_required(login_url='login')
def home(request):
    return render(request, 'home.html')

# PERFORMANCE PREDICTION
@login_required(login_url='login')
def performance(request):
    return render(request, 'performance.html', _get_model_metrics_context())

# RESULT PREDICTION
@login_required(login_url='login')
def result_prediction(request):
    return render(request, 'result_prediction.html', _get_model_metrics_context())


@login_required(login_url='login')
def predict(request):
    if request.method != "POST":
        return redirect('performance')

    try:
        model, _ = _load_model_artifacts()
        feature_frame = _build_feature_frame(request)
        score = float(model.predict(feature_frame)[0])
        grade = _score_to_grade(score)

        prediction_text = f"Predicted Overall Score: {score:.2f}"
        request.session['last_prediction'] = prediction_text
        request.session['last_grade'] = grade

        _save_prediction_record(
            request,
            prediction_text=prediction_text,
            predicted_score=score,
            predicted_grade=grade,
        )

        return render(
            request,
            'result.html',
            {
                'prediction': request.session['last_prediction'],
                'grade': grade,
            },
        )
    except FileNotFoundError as error:
        prediction_text = 'Model files not found. Please run train_model.py first.'
        _save_prediction_record(request, prediction_text=prediction_text, predicted_grade='')

        return render(
            request,
            'result.html',
            {
                'prediction': prediction_text,
                'error': str(error),
            },
        )
    except Exception as error:
        prediction_text = 'Prediction failed due to invalid input or model mismatch.'
        _save_prediction_record(request, prediction_text=prediction_text, predicted_grade='')

        return render(
            request,
            'result.html',
            {
                'prediction': prediction_text,
                'error': str(error),
            },
        )


@login_required(login_url='login')
def result(request):
    prediction = request.session.get('last_prediction', 'No prediction generated yet.')
    grade = request.session.get('last_grade')

    return render(
        request,
        'result.html',
        {
            'prediction': prediction,
            'grade': grade,
        },
    )