"""12-12: the Kaggle GPU quota left this week.  tools/dock.sh run python exp/2026-12-12/quota.py"""
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest as R

a = KaggleApi()
a.authenticate()
with a.build_kaggle_client() as k:
    print(k.kernels.kernels_api_client.get_accelerator_quota_statistics(R()))
