from django import forms
from .models import Employee

_field_attrs = {'class': 'form-control bg-dark text-light border-secondary'}


class EmployeeForm(forms.ModelForm):
    """Используется при добавлении сотрудника из списка (без фото — фото через профиль)"""
    class Meta:
        model = Employee
        fields = ['first_name', 'last_name', 'position']
        widgets = {
            'first_name': forms.TextInput(attrs=_field_attrs),
            'last_name': forms.TextInput(attrs=_field_attrs),
            'position': forms.TextInput(attrs=_field_attrs),
        }


class EmployeeInfoForm(forms.ModelForm):
    """Редактирование базовой информации сотрудника на странице профиля"""
    class Meta:
        model = Employee
        fields = ['first_name', 'last_name', 'position']
        widgets = {
            'first_name': forms.TextInput(attrs=_field_attrs),
            'last_name': forms.TextInput(attrs=_field_attrs),
            'position': forms.TextInput(attrs=_field_attrs),
        }
