from rest_framework import serializers


class DetectionSerializer(serializers.Serializer):
    employee_id = serializers.IntegerField()
    camera_id = serializers.IntegerField()
    confidence = serializers.FloatField(min_value=0.0, max_value=100.0)
