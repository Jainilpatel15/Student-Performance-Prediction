from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('records/', views.records, name='records'),
    path('performance/', views.performance, name='performance'),
    path('result-prediction/', views.result_prediction, name='result_prediction'),
    path('predict/', views.predict, name='predict'),
    path('result/', views.result, name='result'),
    path('logout/', views.logout_view, name='logout'),
    
    # API endpoints
    path('api/record/<int:record_id>/delete/', views.delete_record, name='api_delete_record'),
    path('api/record/<int:record_id>/update/', views.update_record, name='api_update_record'),
    path('api/dashboard-stats/', views.api_dashboard_stats, name='api_dashboard_stats'),
]