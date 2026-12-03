"""
Dependency injection: settings and services come from app.state.
"""

from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.db.connection import Database
from app.services.agent import ChatAgent
from app.services.ingestion import IngestionService
from app.services.sessions import SessionService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_database(request: Request) -> Database:
    return request.app.state.database


def get_ingestion(request: Request) -> IngestionService:
    return request.app.state.ingestion


def get_agent(request: Request) -> ChatAgent:
    return request.app.state.agent


def get_sessions(request: Request) -> SessionService:
    return request.app.state.sessions
