from datetime import datetime
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from visfor.database import Base


class AnalysisRecord(Base):
    __tablename__ = "analysis_records"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    filename: Mapped[str] = mapped_column(String, nullable=False)
    document_type: Mapped[str] = mapped_column(String, nullable=False)
    fraud_score: Mapped[float] = mapped_column(Float, nullable=False)
    verdict: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    processing_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    pdf_page_analyzed: Mapped[int | None] = mapped_column(Integer, nullable=True)

    layer_results: Mapped[list["LayerResultRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )


class LayerResultRecord(Base):
    __tablename__ = "layer_results"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    analysis_id: Mapped[str] = mapped_column(
        String, ForeignKey("analysis_records.id"), nullable=False
    )
    layer_name: Mapped[str] = mapped_column(String, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    analysis: Mapped["AnalysisRecord"] = relationship(back_populates="layer_results")
