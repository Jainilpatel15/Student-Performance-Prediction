from django.db import models
from django.contrib.auth.models import User

class StudentRecord(models.Model):
    PREDICTION_TYPE_CHOICES = [
        ("performance", "Performance"),
        ("result", "Result"),
        ("unknown", "Unknown"),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="student_records",
    )
    prediction_type = models.CharField(
        max_length=20,
        choices=PREDICTION_TYPE_CHOICES,
        default="unknown",
    )

    # Personal Details
    name = models.CharField(max_length=100, blank=True, default="")
    student_id = models.CharField(max_length=50, blank=True, default="")
    gender = models.CharField(max_length=10, blank=True, default="")
    age = models.IntegerField(null=True, blank=True)
    study_level = models.CharField(max_length=20, blank=True, default="")
    course = models.CharField(max_length=100, blank=True, default="")

    # Study Details
    study_hours = models.FloatField(default=0)
    attendance = models.FloatField(default=0)
    previous_marks = models.FloatField(default=0)
    sleep_hours = models.FloatField(null=True, blank=True)
    internet_usage = models.CharField(max_length=20, blank=True, default="")
    participation = models.CharField(max_length=30, blank=True, default="")
    assignment = models.CharField(max_length=30, blank=True, default="")
    prep = models.CharField(max_length=30, blank=True, default="")

    # Prediction Result
    predicted_score = models.FloatField(null=True, blank=True)
    predicted_grade = models.CharField(max_length=2, blank=True, default="")
    predicted_result = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        student_name = self.name or "Unknown"
        return f"{student_name} - {self.predicted_result}"