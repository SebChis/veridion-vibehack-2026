import re
import bisect
from typing import List, Dict, Any, Optional, Union, Tuple, Set
from collections import defaultdict

try:
    import pyroaring as pr
    HAS_ROARING = True
except ImportError:
    HAS_ROARING = False

COUNTRY_MAP = {
    'romania': 'ro', 'switzerland': 'ch', 'united states': 'us', 'usa': 'us',
    'u.s.': 'us', 'america': 'us', 'germany': 'de', 'france': 'fr', 'uk': 'gb',
    'united kingdom': 'gb', 'spain': 'es', 'italy': 'it', 'netherlands': 'nl',
    'sweden': 'se', 'norway': 'no', 'denmark': 'dk', 'finland': 'fi', 'iceland': 'is',
    'europe': None, 'scandinavia': ['se', 'no', 'dk', 'fi', 'is'], 'asia': None, 'north america': None,
}

INDUSTRY_KEYWORDS = {
    'logistic': 'logistics', 'logistics': 'logistics', 'transportation': 'transportation',
    'shipping': 'shipping', 'freight': 'freight', 'software': 'software', 'saas': 'saas',
    'cloud': 'cloud', 'hr tech': 'hr', 'human resources': 'hr', 'pharmaceutical': 'pharmaceutical',
    'pharma': 'pharmaceutical', 'biotech': 'biotechnology', 'biotechnology': 'biotechnology',
    'construction': 'construction', 'contractor': 'construction', 'engineering': 'engineering',
    'civil': 'construction', 'fintech': 'fintech', 'banking': 'banking', 'payments': 'payments',
    'clean energy': 'clean energy', 'renewable energy': 'renewable energy', 'solar': 'solar',
    'wind': 'wind', 'battery': 'battery', 'electric vehicle': 'electric vehicle', 'ev': 'electric vehicle',
    'food': 'food and beverage', 'beverage': 'food and beverage', 'packaging': 'packaging',
    'cosmetics': 'cosmetics', 'beauty': 'cosmetics', 'e-commerce': 'e-commerce',
    'ecommerce': 'e-commerce', 'retail': 'retail', 'shopify': 'e-commerce',
    'manufacturing': 'manufacturing', 'manufacturer': 'manufacturing',
    'equipment': 'equipment', 'machinery': 'equipment',
}

class SegmentTree:
    def __init__(self, pairs: List[Tuple[float, Union[int, str]]], use_bitmap: bool = False):
        if not pairs:
            self.n = 0
            self.tree = []
            return
        pairs.sort(key=lambda x: x[0])
        self.values = [v for v, _ in pairs]
        self.ids = [id for _, id in pairs]
        self.n = len(pairs)
        self.use_bitmap = use_bitmap and HAS_ROARING
        self.tree = [None] * (4 * self.n)
        self._build(1, 0, self.n - 1)

    def _build(self, node, left, right):
        if left == right:
            if self.use_bitmap:
                self.tree[node] = pr.BitMap([self.ids[left]])
            else:
                self.tree[node] = {self.ids[left]}
        else:
            mid = (left + right) // 2
            self._build(node * 2, left, mid)
            self._build(node * 2 + 1, mid + 1, right)
            if self.use_bitmap:
                self.tree[node] = self.tree[node * 2] | self.tree[node * 2 + 1]
            else:
                self.tree[node] = self.tree[node * 2].union(self.tree[node * 2 + 1])

    def query_range(self, min_val: Optional[float], max_val: Optional[float]) -> Set[str]:
        if self.n == 0:
            return set()
        if min_val is None and max_val is None:
            return set(self.ids) if not self.use_bitmap else set(self.tree[1])
        lo = 0
        hi = self.n - 1
        if min_val is not None:
            lo = bisect.bisect_left(self.values, min_val)
        if max_val is not None:
            hi = bisect.bisect_right(self.values, max_val) - 1
        if lo > hi:
            return set()
        result = self._query(1, 0, self.n - 1, lo, hi)
        if self.use_bitmap:
            return set(result)
        return result

    def _query(self, node, left, right, ql, qr):
        if ql <= left and right <= qr:
            return self.tree[node]
        mid = (left + right) // 2
        if qr <= mid:
            return self._query(node * 2, left, mid, ql, qr)
        elif ql > mid:
            return self._query(node * 2 + 1, mid + 1, right, ql, qr)
        else:
            left_res = self._query(node * 2, left, mid, ql, qr)
            right_res = self._query(node * 2 + 1, mid + 1, right, ql, qr)
            if self.use_bitmap:
                return left_res | right_res
            else:
                return left_res.union(right_res)

class StructuredFilter:
    def __init__(self, companies: List[Dict[str, Any]], use_bitmap: bool = True):
        self.companies = companies
        self.use_bitmap = use_bitmap and HAS_ROARING
        self._rebuild_indexes()

    def _rebuild_indexes(self):
        if self.use_bitmap:
            self.country_index = defaultdict(pr.BitMap)
            self.public_ids = pr.BitMap()
            self.private_ids = pr.BitMap()
            self.business_model_index = defaultdict(pr.BitMap)
            self.target_market_index = defaultdict(pr.BitMap)
            self.core_offering_index = defaultdict(pr.BitMap)
        else:
            self.country_index = defaultdict(set)
            self.public_ids = set()
            self.private_ids = set()
            self.business_model_index = defaultdict(set)
            self.target_market_index = defaultdict(set)
            self.core_offering_index = defaultdict(set)

        revenue_pairs = []
        employee_pairs = []
        year_pairs = []

        self.id_to_company = {}
        self.id_to_index = {}
        self.id_to_int = {}
        self.int_to_id = {}

        for idx, comp in enumerate(self.companies):
            cid = comp['id']
            self.id_to_company[cid] = comp
            self.id_to_index[cid] = idx
            int_id = idx
            self.id_to_int[cid] = int_id
            self.int_to_id[int_id] = cid

            if country := comp.get('country'):
                if self.use_bitmap:
                    self.country_index[country.lower()].add(int_id)
                else:
                    self.country_index[country.lower()].add(cid)

            is_pub = comp.get('is_public')
            if is_pub is True:
                if self.use_bitmap:
                    self.public_ids.add(int_id)
                else:
                    self.public_ids.add(cid)
            elif is_pub is False:
                if self.use_bitmap:
                    self.private_ids.add(int_id)
                else:
                    self.private_ids.add(cid)

            for bm in comp.get('business_model') or []:
                if self.use_bitmap:
                    self.business_model_index[bm.lower()].add(int_id)
                else:
                    self.business_model_index[bm.lower()].add(cid)

            for tm in comp.get('target_markets') or []:
                if self.use_bitmap:
                    self.target_market_index[tm.lower()].add(int_id)
                else:
                    self.target_market_index[tm.lower()].add(cid)

            for co in comp.get('core_offerings') or []:
                if self.use_bitmap:
                    self.core_offering_index[co.lower()].add(int_id)
                else:
                    self.core_offering_index[co.lower()].add(cid)

            if (rev := comp.get('revenue')) is not None:
                revenue_pairs.append((rev, int_id))
            if (emp := comp.get('employee_count')) is not None:
                employee_pairs.append((emp, int_id))
            if (yr := comp.get('year_founded')) is not None:
                year_pairs.append((yr, int_id))

        self.revenue_tree = SegmentTree(revenue_pairs, use_bitmap=self.use_bitmap)
        self.employee_tree = SegmentTree(employee_pairs, use_bitmap=self.use_bitmap)
        self.year_tree = SegmentTree(year_pairs, use_bitmap=self.use_bitmap)

        self.deleted_ids = set()

    def _range_ids(self, min_val=None, max_val=None, field='revenue') -> Set[str]:
        if field == 'revenue':
            int_ids = self.revenue_tree.query_range(min_val, max_val)
        elif field == 'employee':
            int_ids = self.employee_tree.query_range(min_val, max_val)
        elif field == 'year':
            int_ids = self.year_tree.query_range(min_val, max_val)
        else:
            raise ValueError(f"Unknown field: {field}")
        return {self.int_to_id[i] for i in int_ids if i in self.int_to_id}

    def _values_to_ids(self, index, values: Optional[Union[str, List[str]]]):
        if values is None:
            return None
        if isinstance(values, str):
            values = [values]
        norm_vals = [v.lower() for v in values]
        if self.use_bitmap:
            result = pr.BitMap()
            for v in norm_vals:
                result |= index.get(v, pr.BitMap())
            return {self.int_to_id[i] for i in result}
        else:
            result = set()
            for v in norm_vals:
                result.update(index.get(v, set()))
            return result

    def _naics_matches(self, comp: Dict, naics_codes: List[str]) -> bool:
        codes = []
        if comp.get('primary_naics') and isinstance(comp['primary_naics'], dict):
            codes.append(comp['primary_naics'].get('code', ''))
        for sec in comp.get('secondary_naics') or []:
            if isinstance(sec, dict):
                codes.append(sec.get('code', ''))
        codes = [c for c in codes if c]
        if not codes:
            return False
        for req in naics_codes:
            req_str = str(req)
            if any(c.startswith(req_str) for c in codes):
                return True
        return False

    def filter(self, *, country: Optional[Union[str, List[str]]] = None, revenue_min: Optional[float] = None,
               revenue_max: Optional[float] = None, employee_min: Optional[int] = None, employee_max: Optional[int] = None,
               year_min: Optional[int] = None, year_max: Optional[int] = None, is_public: Optional[bool] = None,
               naics_codes: Optional[List[str]] = None, business_models: Optional[List[str]] = None,
               target_markets: Optional[List[str]] = None, core_offerings: Optional[List[str]] = None,
               skip_missing: bool = False, return_indices: bool = False) -> Union[List[int], List[Dict]]:
        candidate_sets = []

        if country is not None:
            ids = self._values_to_ids(self.country_index, country)
            if ids is not None: candidate_sets.append(ids)
        if is_public is not None:
            int_set = self.public_ids if is_public else self.private_ids
            ids = {self.int_to_id[i] for i in int_set} if self.use_bitmap else int_set
            candidate_sets.append(ids)
        if business_models is not None:
            ids = self._values_to_ids(self.business_model_index, business_models)
            if ids is not None: candidate_sets.append(ids)
        if target_markets is not None:
            ids = self._values_to_ids(self.target_market_index, target_markets)
            if ids is not None: candidate_sets.append(ids)
        if core_offerings is not None:
            ids = self._values_to_ids(self.core_offering_index, core_offerings)
            if ids is not None: candidate_sets.append(ids)

        rev_ids = self._range_ids(revenue_min, revenue_max, field='revenue')
        if rev_ids is not None: candidate_sets.append(rev_ids)
        emp_ids = self._range_ids(employee_min, employee_max, field='employee')
        if emp_ids is not None: candidate_sets.append(emp_ids)
        year_ids = self._range_ids(year_min, year_max, field='year')
        if year_ids is not None: candidate_sets.append(year_ids)

        candidate_sets = [s for s in candidate_sets if s is not None]
        if not candidate_sets:
            all_ids = set(self.id_to_company.keys()) - self.deleted_ids
            result_ids = all_ids
        else:
            candidate_sets.sort(key=len)
            result_ids = candidate_sets[0].copy()
            for s in candidate_sets[1:]:
                result_ids.intersection_update(s)
                if not result_ids: break
            result_ids -= self.deleted_ids

        if naics_codes and result_ids:
            final_ids = set()
            for cid in result_ids:
                comp = self.id_to_company[cid]
                if self._naics_matches(comp, naics_codes):
                    final_ids.add(cid)
            result_ids = final_ids

        if return_indices:
            return [self.id_to_index[cid] for cid in result_ids if cid in self.id_to_index]
        return [self.id_to_company[cid] for cid in result_ids if cid in self.id_to_company]

def parse_query(query: str) -> Dict[str, Any]:
    filters = {}
    query_lower = query.lower()

    for name, code in COUNTRY_MAP.items():
        if name in query_lower:
            if code is not None: filters['country'] = code
            break

    if 'public' in query_lower: filters['is_public'] = True
    elif 'private' in query_lower: filters['is_public'] = False

    emp_match = re.search(r'(more than|over|>|≥|at least)\s*([\d,]+)\s*employees?', query_lower)
    if emp_match: filters['employee_min'] = int(emp_match.group(2).replace(',', ''))
    
    emp_match = re.search(r'(less than|under|<|≤|fewer than)\s*([\d,]+)\s*employees?', query_lower)
    if emp_match: filters['employee_max'] = int(emp_match.group(2).replace(',', ''))
    
    emp_match = re.search(r'([\d,]+)\s*employees?', query_lower)
    if emp_match and 'employee_min' not in filters and 'employee_max' not in filters:
        filters['employee_min'] = int(emp_match.group(1).replace(',', ''))

    rev_match = re.search(r'revenue\s*(over|>|≥|at least)?\s*\$?([\d,]+)\s*(million|billion|m|b)?', query_lower)
    if rev_match:
        val = float(rev_match.group(2).replace(',', ''))
        unit = rev_match.group(3)
        if unit in ('billion', 'b'): val *= 1_000_000_000
        elif unit in ('million', 'm'): val *= 1_000_000
        filters['revenue_min'] = val

    year_match = re.search(r'founded\s+(after|since|>|≥)\s*(\d{4})', query_lower)
    if year_match: filters['year_min'] = int(year_match.group(2))
    
    year_match = re.search(r'founded\s+(before|prior to|<|≤)\s*(\d{4})', query_lower)
    if year_match: filters['year_max'] = int(year_match.group(2))
    
    year_match = re.search(r'startups?\s+founded\s+after\s+(\d{4})', query_lower)
    if year_match: filters['year_min'] = int(year_match.group(1))

    tokens = set()
    for word, mapped in INDUSTRY_KEYWORDS.items():
        if word in query_lower: tokens.add(mapped)
    if tokens: filters['business_models'] = list(tokens)

    return filters

def apply_filters_with_relaxation(
    structured_filter: StructuredFilter,
    filter_kwargs: Dict[str, Any],
    bm25_results: List[Tuple[str, float]],
    sem_results: List[Tuple[str, float]]
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    if not filter_kwargs:
        return bm25_results, sem_results

    filter_priority = ['business_models', 'target_markets', 'core_offerings', 'country', 'is_public']
    current_filters = filter_kwargs.copy()

    while True:
        filtered_companies = structured_filter.filter(**current_filters)
        filtered_ids = {c['id'] for c in filtered_companies}
        bm25_f = [(cid, s) for cid, s in bm25_results if cid in filtered_ids]
        sem_f = [(cid, s) for cid, s in sem_results if cid in filtered_ids]

        if bm25_f or sem_f: return bm25_f, sem_f

        removed = False
        for key in filter_priority:
            if key in current_filters:
                del current_filters[key]
                removed = True
                break
        if not removed: break
    return [], []