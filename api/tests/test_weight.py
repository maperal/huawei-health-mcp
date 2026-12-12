"""
Tests for weight / body composition support.
"""

import pytest
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

from httpx import AsyncClient

from src.auth import OAuthManager, TokenData
from src.config import get_settings
from src.huawei_client import HuaweiClient

# Shape of a Health Kit sampleSet:polymerize response (times in nanoseconds).
RAW_WEIGHT = {
    "group": [
        {
            "sampleSet": [
                {
                    "dataCollectorId": "derived:com.huawei.instantaneous.body_weight:scale",
                    "samplePoints": [
                        {
                            "startTime": 1765440000000000000,  # 2025-12-11T08:00:00Z
                            "endTime": 1765440000000000000,
                            "dataTypeName": "com.huawei.instantaneous.body_weight",
                            "value": [
                                {"fieldName": "body_weight", "floatValue": 78.4},
                                {"fieldName": "bmi", "floatValue": 24.2},
                                {"fieldName": "body_fat_rate", "floatValue": 18.5},
                                {"fieldName": "muscle_mass", "floatValue": 60.1},
                                {"fieldName": "skeletal_musclel_mass", "floatValue": 34.7},
                                {"fieldName": "body_age", "integerValue": 38},
                                {"fieldName": "new_huawei_field", "floatValue": 1.0},
                            ],
                        },
                        {
                            "startTime": 1765353600000000000,  # 2025-12-10T08:00:00Z
                            "value": [{"fieldName": "body_weight", "floatValue": 78.9}],
                        },
                    ],
                }
            ]
        }
    ]
}


@pytest.fixture
def huawei(mock_storage):
    oauth = MagicMock(spec=OAuthManager)
    oauth.get_valid_token = AsyncMock(
        return_value=TokenData(access_token="t", refresh_token="r", expires_in=3600)
    )
    return HuaweiClient(oauth, mock_storage)


def test_parse_body_weight_maps_fields_and_sorts():
    records = HuaweiClient.parse_body_weight(RAW_WEIGHT)
    assert [r["timestamp"] for r in records] == [
        "2025-12-10T08:00:00Z",
        "2025-12-11T08:00:00Z",
    ]
    latest = records[-1]
    assert latest["weight_kg"] == 78.4
    assert latest["bmi"] == 24.2
    assert latest["body_fat_percent"] == 18.5
    assert latest["muscle_mass_kg"] == 60.1
    assert latest["skeletal_muscle_mass_kg"] == 34.7
    assert latest["body_age"] == 38
    assert latest["new_huawei_field"] == 1.0
    assert latest["source"].startswith("derived:")


def test_parse_body_weight_handles_millisecond_times_and_empty():
    raw = {"group": [{"sampleSet": [{"samplePoints": [
        {"startTime": 1765440000000, "value": [{"fieldName": "body_weight", "floatValue": 70}]}
    ]}]}]}
    assert HuaweiClient.parse_body_weight(raw)[0]["timestamp"] == "2025-12-11T08:00:00Z"
    assert HuaweiClient.parse_body_weight({}) == []


@pytest.mark.asyncio
async def test_get_weight_sends_polymerize_request(huawei: HuaweiClient):
    request = AsyncMock(return_value=RAW_WEIGHT)
    with patch.object(huawei, "_request_with_retries", request):
        records = await huawei.get_weight(date(2025, 12, 1), date(2025, 12, 11))

    assert len(records) == 2
    method, path, _headers, payload = request.call_args.args
    assert (method, path) == ("POST", "/sampleSet:polymerize")
    assert payload["polymerizeWith"] == [{"dataTypeName": "com.huawei.instantaneous.body_weight"}]
    assert payload["startTime"] == 1764547200000  # 2025-12-01T00:00:00Z in ms
    assert payload["endTime"] > payload["startTime"]


@pytest.mark.asyncio
async def test_get_weight_splits_long_ranges(huawei: HuaweiClient):
    request = AsyncMock(return_value={})
    with patch.object(huawei, "_request_with_retries", request):
        await huawei.get_weight(date(2025, 1, 1), date(2025, 3, 31))  # 90 days
    assert request.await_count == 3


@pytest.mark.asyncio
async def test_get_weight_uses_cache(huawei: HuaweiClient, mock_storage):
    mock_storage.get_cached_data = AsyncMock(return_value={"records": [{"weight_kg": 1}]})
    request = AsyncMock()
    with patch.object(huawei, "_request_with_retries", request):
        assert await huawei.get_weight(date(2025, 1, 1), date(2025, 1, 2)) == [{"weight_kg": 1}]
    request.assert_not_called()


def test_default_scope_includes_weight_and_body_fat():
    scopes = get_settings().huawei_scope.split()
    assert "https://www.huawei.com/healthkit/heightweight.read" in scopes
    assert "https://www.huawei.com/healthkit/bodyfat.read" in scopes


class TestWeightRoute:
    @pytest.mark.asyncio
    async def test_returns_records_and_latest(self, client: AsyncClient):
        mock_client = AsyncMock()
        mock_client.get_weight = AsyncMock(
            return_value=HuaweiClient.parse_body_weight(RAW_WEIGHT)
        )
        with patch("src.main.huawei_client", mock_client):
            response = await client.get(
                "/api/v1/weight?start_date=2025-12-01&end_date=2025-12-11"
            )
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2
        assert data["start_date"] == "2025-12-01"
        assert data["latest"]["weight_kg"] == 78.4
        assert data["latest"]["skeletal_muscle_mass_kg"] == 34.7
        assert "body_fat_kg" not in data["latest"]  # absent fields are omitted
        mock_client.get_weight.assert_awaited_once_with(date(2025, 12, 1), date(2025, 12, 11))

    @pytest.mark.asyncio
    async def test_defaults_to_last_30_days(self, client: AsyncClient):
        mock_client = AsyncMock()
        mock_client.get_weight = AsyncMock(return_value=[])
        with patch("src.main.huawei_client", mock_client):
            response = await client.get("/api/v1/weight?end_date=2025-12-30")
        assert response.status_code == 200
        assert response.json()["start_date"] == "2025-12-01"
        assert response.json()["count"] == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "query",
        [
            "start_date=2025-12-10&end_date=2025-12-01",
            "start_date=2024-01-01&end_date=2025-12-01",
            "start_date=bad",
        ],
    )
    async def test_rejects_bad_ranges(self, client: AsyncClient, query: str):
        mock_client = AsyncMock()
        with patch("src.main.huawei_client", mock_client):
            response = await client.get(f"/api/v1/weight?{query}")
        assert response.status_code == 400
