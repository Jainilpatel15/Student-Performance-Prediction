from django.urls import path
from . import views

urlpatterns = [
    path('', views.user_login, name='login'),
    path('register/', views.register, name='register'),
    path('home/', views.home, name='home'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('records/', views.records, name='records'),
    path('performance/', views.performance, name='performance'),
    path('result-prediction/', views.result_prediction, name='result_prediction'),
    path('predict/', views.predict, name='predict'),
    path('result/', views.result, name='result'),
    path('logout/', views.user_logout, name='logout'),
]