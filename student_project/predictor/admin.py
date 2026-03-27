from django.contrib import admin
from .models import StudentRecord


@admin.register(StudentRecord)
class StudentRecordAdmin(admin.ModelAdmin):
	list_display = (
		"id",
		"name",
		"student_id",
		"prediction_type",
		"study_hours",
		"attendance",
		"predicted_score",
		"predicted_grade",
		"created_at",
	)
	list_filter = ("prediction_type", "gender", "study_level", "created_at")
	search_fields = ("name", "student_id", "course", "predicted_result")
	ordering = ("-created_at",)
