from django.contrib import admin
from django.urls import path, include   # 👉 include add kiya

urlpatterns = [
    path('admin/', admin.site.urls),

    # 👉 predictor app connect
    path('', include('predictor.urls')),
]