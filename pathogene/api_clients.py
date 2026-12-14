import asyncio
import httpx
from typing import Optional, Dict, Any
import config

class BaseAPIClient:
    """Базовый класс с retry-логикой и fallback."""

    def __init__(self, base_url: str, timeout: int = config.config.api.TIMEOUT_SEC,
                 max_retries: int = config.config.api.MAX_RETRIES,
                 fallback_url: Optional[str] = None):
        self.base_url = base_url
        self.fallback_url = fallback_url
        self.timeout = timeout
        self.max_retries = max_retries

    async def _request_with_retry(self, method: str, endpoint: str,
                                  **kwargs) -> Optional[Dict[str, Any]]:
        urls = [self.base_url] + ([self.fallback_url] if self.fallback_url else [])
        for url in urls:
            for attempt in range(self.max_retries):
                try:
                    async with httpx.AsyncClient(timeout=self.timeout) as client:
                        resp = await client.request(method, f"{url}{endpoint}", **kwargs)
                        resp.raise_for_status()
                        return resp.json()
                except (httpx.HTTPError, httpx.TimeoutException):
                    await asyncio.sleep(2 ** attempt)  # экспоненциальная задержка
        return None  # все попытки исчерпаны


class ClinVarClient(BaseAPIClient):
    """Клиент NCBI ClinVar API."""

    def __init__(self):
        super().__init__(base_url=config.config.api.CLINVAR_API_URL)

    async def get_variant_status(self, variant_id: str) -> Optional[Dict]:
        params = {"db": "clinvar", "term": variant_id, "retmode": "json"}
        return await self._request_with_retry("GET", "/", params=params)


class EnsemblVEPClient(BaseAPIClient):
    """Клиент Ensembl VEP REST API."""

    def __init__(self):
        super().__init__(
            base_url=config.config.api.ENSEMBL_VEP_URL,
            fallback_url=config.config.api.BACKUP_API_URL
        )

    async def annotate_variant(self, chrom: str, pos: int,
                               ref: str, alt: str) -> Optional[Dict]:
        endpoint = f"/{chrom}/{pos}/{ref}/{alt}"
        headers = {"Content-Type": "application/json"}
        return await self._request_with_retry("GET", endpoint, headers=headers)


class AnnotatorOrchestrator:
    """Параллельное обогащение списка кандидатов."""

    def __init__(self):
        self.clinvar = ClinVarClient()
        self.vep = EnsemblVEPClient()

    async def enrich(self, variants: list) -> list:
        tasks = [self._enrich_one(v) for v in variants]
        return await asyncio.gather(*tasks)

    async def _enrich_one(self, variant: dict) -> dict:
        clinvar_task = self.clinvar.get_variant_status(variant.get("ID", ""))
        vep_task = self.vep.annotate_variant(
            variant["CHROM"], variant["POS"],
            variant["REF"], variant["ALT"]
        )
        clinvar_res, vep_res = await asyncio.gather(clinvar_task, vep_task)
        variant["clinvar_status"] = (clinvar_res or {}).get("status", "unknown")
        variant["vep_consequence"] = (vep_res or {}).get("most_severe", "unknown")
        return variant
