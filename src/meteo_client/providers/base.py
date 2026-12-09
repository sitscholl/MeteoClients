from collections.abc import Iterable
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from zoneinfo import ZoneInfo

from ..models import MeteoRequest, MeteoResponse, StationInfo

logger = logging.getLogger(__name__)

class MeteoProvider(ABC):
    """
    Abstract base class for meteorological data handlers.
    
    This class defines the interface for retrieving, processing, and validating
    meteorological data from various sources.
    """

    @classmethod
    @abstractmethod
    def name(cls):
        ...

    @property
    @abstractmethod
    def freq(self) -> str | None:
        """Return the measurement frequency, or None when sensors have different frequencies"""
        ...

    @property
    @abstractmethod
    def inclusive(self):
        """Return string indicating if query calls to the provider are left or right inclusive or both. Must be one of 'left', 'right' or 'both'."""
        ...

    @abstractmethod
    async def __aenter__(self):
        """Enter async context management."""
        return self

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context management."""
        ...

    @abstractmethod
    async def get_station_info(self, station_id: str | None = None) -> dict[str, StationInfo] | StationInfo:
        """
        Return all stations or one station; raise KeyError for an unknown station.

        Args:
            station_id (str): The unique identifier for the station.
        """
        ...

    @abstractmethod
    async def get_sensors(self) -> Iterable[str]:
        """
        Get an iterable of available sensors for the given provider
        """
        ...


    @abstractmethod
    async def _get_data(self, request: MeteoRequest) -> MeteoResponse:
        ...

    async def get_data(
        self, 
        station_ids: list[str],
        start: datetime, 
        end: datetime, 
        sensors: list[str] | None = None
        ) -> MeteoResponse:
        """
        Public facing method to request data
        """
        
        meteo_request = MeteoRequest(
            station_ids = station_ids,
            start = start,
            end = end,
            sensors = sensors
        )
        return await self._get_data(meteo_request)
