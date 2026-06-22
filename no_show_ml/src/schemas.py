"""Pydantic v2 schemas for the prediction API.

The request mirrors the *raw* fields a caller naturally has; the server derives
WaitingDays and the other engineered features internally so callers never have
to replicate feature logic.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class AppointmentRequest(BaseModel):
    gender: Literal["M", "F"]
    scheduled_day: datetime = Field(..., description="When the appointment was booked")
    appointment_day: datetime = Field(..., description="The appointment date")
    age: int = Field(..., ge=0, le=120)
    neighbourhood: str
    scholarship: int = Field(0, ge=0, le=1)
    hipertension: int = Field(0, ge=0, le=1)
    diabetes: int = Field(0, ge=0, le=1)
    alcoholism: int = Field(0, ge=0, le=1)
    handcap: int = Field(0, ge=0, description="Count of disabilities (0+)")
    sms_received: int = Field(0, ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "gender": "F",
                    "scheduled_day": "2016-04-29T18:38:08Z",
                    "appointment_day": "2016-05-10T00:00:00Z",
                    "age": 62,
                    "neighbourhood": "JARDIM DA PENHA",
                    "scholarship": 0,
                    "hipertension": 1,
                    "diabetes": 0,
                    "alcoholism": 0,
                    "handcap": 0,
                    "sms_received": 1,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    no_show_probability: float = Field(..., ge=0.0, le=1.0)
    will_no_show: bool
    threshold: float
    waiting_days: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_metadata: dict | None = None
