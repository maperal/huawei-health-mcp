"""
Weight and body composition routes.
"""

from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Query

from ..huawei_client import HuaweiClient, HuaweiAPIError
from ..main import get_huawei_client
from ..models import WeightRecord, WeightResponse

router = APIRouter()

DEFAULT_RANGE_DAYS = 30
MAX_RANGE_DAYS = 366


def _parse_date(value: str, name: str):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=400, detail=f"{name} must be YYYY-MM-DD")


@router.get("/weight", response_model=WeightResponse, response_model_exclude_none=True)
async def get_weight(
    start_date: Optional[str] = Query(
        None, description="First day (YYYY-MM-DD). Defaults to 30 days before end_date."
    ),
    end_date: Optional[str] = Query(None, description="Last day (YYYY-MM-DD). Defaults to today."),
    client: HuaweiClient = Depends(get_huawei_client),
):
    """
    Get weight records with body composition (body fat, muscle mass, skeletal
    muscle, BMI, water, visceral fat, bone mass, BMR...) from Huawei Health.
    """
    end = _parse_date(end_date, "end_date") if end_date else datetime.now().date()
    start = (
        _parse_date(start_date, "start_date")
        if start_date
        else end - timedelta(days=DEFAULT_RANGE_DAYS - 1)
    )
    if start > end:
        raise HTTPException(status_code=400, detail="start_date must be on or before end_date")
    if (end - start).days + 1 > MAX_RANGE_DAYS:
        raise HTTPException(
            status_code=400, detail=f"Date range cannot exceed {MAX_RANGE_DAYS} days"
        )

    try:
        records = [WeightRecord(**r) for r in await client.get_weight(start, end)]
    except HuaweiAPIError as e:
        raise HTTPException(
            status_code=e.status_code or 500,
            detail={"error": str(e), "code": e.error_code},
        )

    return WeightResponse(
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        count=len(records),
        latest=records[-1] if records else None,
        data=records,
    )
