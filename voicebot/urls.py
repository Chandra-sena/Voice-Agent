
from django.urls import path
from .views import index_view, ask_ai_view

urlpatterns = [
    # This path points to our main HTML page
    path('', index_view, name='index'),

    # This path is the API endpoint for our AI brain
    path('api/ask/', ask_ai_view, name='ask_ai'),
]