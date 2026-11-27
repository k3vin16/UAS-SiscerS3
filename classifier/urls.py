from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('predict/', views.predict_api, name='predict_api'),
    path('sample/<str:spice_name>/', views.get_sample_image, name='get_sample_image'),
]