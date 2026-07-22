# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import flet as ft
import os
import sys

import preprocessing
from model_loader import load_resources


def get_base_path():
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


base_path = get_base_path()
preprocessing.nltk.data.path.append(os.path.join(base_path, 'nltk_data'))
model, vectorizer, error_message = load_resources(base_path)


def result_row(icon, color, text):
    return ft.Row(
        [
            ft.Icon(icon, color=color, size=28),
            ft.Text(text, size=24, weight=ft.FontWeight.BOLD, color=color)
        ],
        alignment=ft.MainAxisAlignment.CENTER
    )


def main(page: ft.Page):
    page.title = "Spam Detector"
    page.vertical_alignment = ft.MainAxisAlignment.CENTER
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    page.theme_mode = ft.ThemeMode.LIGHT
    page.padding = 20

    message_display = ft.Row(
        controls=[
            ft.Text(
                "Please enter your message" if not error_message else error_message,
                size=24,
                weight=ft.FontWeight.BOLD,
                text_align=ft.TextAlign.CENTER,
                color=ft.Colors.RED if error_message else None
            )
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        height=60
    )

    input_field = ft.TextField(
        label="Enter your message here",
        multiline=True,
        width=500,
        height=120,
        border_radius=10,
        min_lines=3,
        disabled=bool(error_message)
    )

    def toggle_theme():
        if error_message:
            return
        page.theme_mode = ft.ThemeMode.DARK if page.theme_mode == ft.ThemeMode.LIGHT else ft.ThemeMode.LIGHT
        page.update()

    def predict():
        if error_message:
            return
        message = input_field.value.strip()
        if not message:
            message_display.controls = [
                ft.Row([
                    ft.Icon(ft.Icons.WARNING, color=ft.Colors.ORANGE, size=24),
                    ft.Text(
                        "Please enter a message!",
                        size=20,
                        weight=ft.FontWeight.BOLD,
                        color=ft.Colors.ORANGE
                    )
                ], alignment=ft.MainAxisAlignment.CENTER)
            ]
        else:
            try:
                processed = preprocessing.preprocess_text(message)
                vectorized = vectorizer.transform([processed])
                prediction = model.predict(vectorized)[0]
                if prediction == 1:
                    message_display.controls = [result_row(ft.Icons.DANGEROUS, ft.Colors.RED, "SPAM")]
                else:
                    message_display.controls = [result_row(ft.Icons.CHECK_CIRCLE, ft.Colors.GREEN, "HAM")]
            except Exception as e:
                message_display.controls = [
                    ft.Row([
                        ft.Icon(ft.Icons.ERROR, color=ft.Colors.RED, size=24),
                        ft.Text(
                            f"Prediction error: {str(e)}",
                            size=24,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.RED
                        )
                    ], alignment=ft.MainAxisAlignment.CENTER)
                ]
        page.update()

    buttons_row = ft.Row(
        controls=[
            ft.ElevatedButton(
                "Change Theme",
                icon=ft.Icons.BRIGHTNESS_6,
                on_click=lambda _: toggle_theme(),
                width=150,
                height=45,
                disabled=bool(error_message)
            ),
            ft.ElevatedButton(
                "Check",
                icon=ft.Icons.SEARCH,
                on_click=lambda _: predict(),
                width=150,
                height=45,
                bgcolor=ft.Colors.BLUE,
                color=ft.Colors.WHITE,
                disabled=bool(error_message)
            )
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        spacing=20
    )

    main_column = ft.Column(
        controls=[
            message_display,
            ft.Container(height=20),
            input_field,
            ft.Container(height=20),
            buttons_row
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=0
    )

    footer = ft.Container(
        content=ft.Row(
            controls=[
                ft.Text(
                    spans=[
                        ft.TextSpan(
                            "Developed by ",
                            ft.TextStyle(
                                color=ft.Colors.BLUE_200,
                                weight=ft.FontWeight.BOLD,
                                decoration=ft.TextDecoration.UNDERLINE,
                            ),
                        ),
                        ft.TextSpan(
                            "Ali Amini",
                            ft.TextStyle(
                                color=ft.Colors.BLUE_200,
                                weight=ft.FontWeight.BOLD,
                                decoration=ft.TextDecoration.UNDERLINE,
                            ),
                            url="https://github.com/AliAminiCode",
                        ),
                        ft.TextSpan(
                            " | Powered by Flet",
                            ft.TextStyle(
                                color=ft.Colors.BLUE_200,
                                weight=ft.FontWeight.BOLD,
                                decoration=ft.TextDecoration.UNDERLINE,
                            ),
                        ),
                    ],
                    size=12,
                    text_align=ft.TextAlign.CENTER,
                ),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
        ),
        bgcolor=ft.Colors.BLUE_GREY_900,
        padding=6,
        bottom=0,
        left=0,
        right=0,
        alignment=ft.alignment.bottom_center,
        border=ft.border.only(top=ft.border.BorderSide(1, ft.Colors.BLUE_GREY)),
    )

    page.add(main_column)
    page.overlay.append(footer)
    page.update()

ft.app(target=main)
