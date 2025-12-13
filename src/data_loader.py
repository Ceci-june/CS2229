"""
DataLoader for MS-MARCO dataset - Query2doc implementation.

Based on the paper:
- Query length: 144 tokens (to include pseudo-documents)
- Passage length: 144 tokens
- Batch size: 64
- k = 4 few-shot examples for prompting

File formats:
- queries.tsv: query_id <TAB> query_text
- collection.tsv: passage_id <TAB> passage_text
- qrels.tsv: query_id <TAB> 0 <TAB> passage_id <TAB> relevance
"""

import os
import random
from typing import Dict, List, Optional, Tuple, Iterator
import pandas as pd
from torch.utils.data import Dataset, DataLoader, IterableDataset


class QueryDataset(Dataset):
    """Dataset for queries (queries.train.tsv, queries.dev.tsv, queries.eval.tsv)."""

    def __init__(self, file_path: str, lazy: bool = False):
        """
        Args:
            file_path: Path to queries TSV file
            lazy: If True, use lazy loading (for large files)
        """
        self.file_path = file_path
        self.lazy = lazy
        self.queries: Dict[str, str] = {}

        if not lazy:
            self._load_all()

    def _load_all(self):
        """Load all queries into memory."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        qid, text = parts[0], parts[1]
                        self.queries[qid] = text

    def __len__(self) -> int:
        if self.lazy:
            # Count lines for lazy loading
            with open(self.file_path, 'r', encoding='utf-8') as f:
                return sum(1 for _ in f)
        return len(self.queries)

    def __getitem__(self, idx) -> Tuple[str, str]:
        if self.lazy:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i == idx:
                        parts = line.strip().split('\t')
                        return parts[0], parts[1]
            raise IndexError(f"Index {idx} out of range")

        qid = list(self.queries.keys())[idx]
        return qid, self.queries[qid]

    def get_by_id(self, qid: str) -> Optional[str]:
        """Get query text by query ID."""
        if self.lazy:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if parts[0] == qid:
                        return parts[1]
            return None
        return self.queries.get(qid)

    def get_random_samples(self, k: int = 4) -> List[Tuple[str, str]]:
        """Get k random query samples for few-shot prompting."""
        if self.lazy:
            # For lazy loading, read all and sample
            all_queries = []
            with open(self.file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        all_queries.append((parts[0], parts[1]))
            return random.sample(all_queries, min(k, len(all_queries)))

        keys = random.sample(list(self.queries.keys()), min(k, len(self.queries)))
        return [(k, self.queries[k]) for k in keys]


class CollectionDataset(IterableDataset):
    """
    Iterable Dataset for passage collection (collection.tsv).
    Uses lazy loading for large files (~8.8M passages).
    """

    def __init__(self, file_path: str):
        """
        Args:
            file_path: Path to collection.tsv
        """
        self.file_path = file_path
        self._length = None

    def __iter__(self) -> Iterator[Tuple[str, str]]:
        """Iterate over passages lazily."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        yield parts[0], parts[1]

    def __len__(self) -> int:
        """Count total passages (cached)."""
        if self._length is None:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                self._length = sum(1 for _ in f)
        return self._length

    def get_by_id(self, pid: str) -> Optional[str]:
        """Get passage text by passage ID."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if parts[0] == pid:
                    return parts[1]
        return None

    def load_to_dict(self, max_passages: Optional[int] = None) -> Dict[str, str]:
        """Load passages into dictionary (use with caution for large files)."""
        passages = {}
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_passages and i >= max_passages:
                    break
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    passages[parts[0]] = parts[1]
        return passages


class QrelsDataset(Dataset):
    """Dataset for relevance judgments (qrels.train.tsv, qrels.dev.tsv)."""

    def __init__(self, file_path: str):
        """
        Args:
            file_path: Path to qrels TSV file

        Format: query_id <TAB> 0 <TAB> passage_id <TAB> relevance
        """
        self.file_path = file_path
        self.qrels: List[Tuple[str, str, int]] = []  # (qid, pid, relevance)
        self.qid_to_pids: Dict[str, List[str]] = {}  # qid -> list of relevant pids

        self._load()

    def _load(self):
        """Load qrels into memory."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 4:
                        qid, _, pid, rel = parts[0], parts[1], parts[2], int(parts[3])
                        self.qrels.append((qid, pid, rel))

                        if rel > 0:  # Only positive relevance
                            if qid not in self.qid_to_pids:
                                self.qid_to_pids[qid] = []
                            self.qid_to_pids[qid].append(pid)

    def __len__(self) -> int:
        return len(self.qrels)

    def __getitem__(self, idx) -> Tuple[str, str, int]:
        return self.qrels[idx]

    def get_relevant_passages(self, qid: str) -> List[str]:
        """Get list of relevant passage IDs for a query."""
        return self.qid_to_pids.get(qid, [])

    def get_all_query_ids(self) -> List[str]:
        """Get all unique query IDs with relevance judgments."""
        return list(self.qid_to_pids.keys())


class Query2DocDataset(Dataset):
    """
    Dataset for Query2doc training/evaluation.
    Combines queries, passages, and relevance judgments.

    Based on paper hyperparameters:
    - max_query_length: 144 (to include pseudo-documents)
    - max_passage_length: 144
    """

    def __init__(
        self,
        queries_path: str,
        collection_path: str,
        qrels_path: str,
        max_query_length: int = 144,
        max_passage_length: int = 144,
        load_collection: bool = False,
        max_collection_size: Optional[int] = None
    ):
        """
        Args:
            queries_path: Path to queries TSV
            collection_path: Path to collection TSV
            qrels_path: Path to qrels TSV
            max_query_length: Max query length (144 as per paper)
            max_passage_length: Max passage length (144 as per paper)
            load_collection: Whether to load collection into memory
            max_collection_size: Limit collection size (for testing)
        """
        self.max_query_length = max_query_length
        self.max_passage_length = max_passage_length

        # Load datasets
        self.queries = QueryDataset(queries_path)
        self.collection = CollectionDataset(collection_path)
        self.qrels = QrelsDataset(qrels_path)

        # Optionally load collection to memory for faster access
        self.passages_dict: Optional[Dict[str, str]] = None
        if load_collection:
            self.passages_dict = self.collection.load_to_dict(max_collection_size)

        # Get query IDs with relevance judgments
        self.query_ids = self.qrels.get_all_query_ids()

    def __len__(self) -> int:
        return len(self.query_ids)

    def __getitem__(self, idx) -> Dict:
        """
        Returns:
            dict with keys: qid, query, pid, passage, relevance
        """
        qid = self.query_ids[idx]
        query = self.queries.get_by_id(qid)

        # Get relevant passage(s)
        relevant_pids = self.qrels.get_relevant_passages(qid)
        pid = relevant_pids[0] if relevant_pids else None

        # Get passage text
        if self.passages_dict:
            passage = self.passages_dict.get(pid, "")
        else:
            passage = self.collection.get_by_id(pid) if pid else ""

        return {
            'qid': qid,
            'query': query or "",
            'pid': pid or "",
            'passage': passage or "",
            'relevance': 1
        }

    def get_few_shot_examples(self, k: int = 4) -> List[Tuple[str, str]]:
        """
        Get k random query-passage pairs for few-shot prompting.
        As per paper: k = 4 in-context examples.
        """
        samples = []
        indices = random.sample(range(len(self)), min(k, len(self)))

        for idx in indices:
            item = self[idx]
            if item['query'] and item['passage']:
                samples.append((item['query'], item['passage']))

        return samples


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4
) -> DataLoader:
    """
    Create DataLoader with paper hyperparameters.

    Args:
        dataset: Dataset instance
        batch_size: Batch size (64 as per paper)
        shuffle: Whether to shuffle
        num_workers: Number of workers

    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


# Convenience functions
def load_msmarco_data(data_dir: str, split: str = 'train') -> Query2DocDataset:
    """
    Load MS-MARCO dataset for a specific split.

    Args:
        data_dir: Path to data/raw directory
        split: 'train', 'dev', or 'eval'

    Returns:
        Query2DocDataset instance
    """
    queries_path = os.path.join(data_dir, 'queries', f'queries.{split}.tsv')
    collection_path = os.path.join(data_dir, 'collection.tsv')
    qrels_path = os.path.join(data_dir, f'qrels.{split}.tsv')

    # Check if qrels exists for this split
    if not os.path.exists(qrels_path):
        qrels_path = os.path.join(data_dir, 'qrels.dev.tsv')  # Fallback

    return Query2DocDataset(
        queries_path=queries_path,
        collection_path=collection_path,
        qrels_path=qrels_path
    )


class PseudoDocDataset(Dataset):
    """
    Dataset for pseudo-documents from intfloat/query2doc_msmarco.

    These are LLM-generated pseudo-documents released by the paper authors.
    Source: https://huggingface.co/datasets/intfloat/query2doc_msmarco
    """

    HUGGINGFACE_BASE_URL = "https://huggingface.co/datasets/intfloat/query2doc_msmarco/resolve/main"
    VALID_SPLITS = ['train', 'dev', 'test', 'trec_dl2019', 'trec_dl2020']

    def __init__(
        self,
        split: str = 'dev',
        local_path: Optional[str] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Args:
            split: 'train', 'dev', 'test', 'trec_dl2019', 'trec_dl2020'
            local_path: Path to local JSONL file (optional)
            cache_dir: Directory to cache downloaded files (optional)
        """
        if split not in self.VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}'. Must be one of {self.VALID_SPLITS}")

        self.split = split
        self.local_path = local_path
        self.cache_dir = cache_dir
        self.data: pd.DataFrame = None
        self.qid_to_pseudodoc: Dict[str, str] = {}

        self._load()

    def _load(self):
        """Load pseudo-documents from local file or HuggingFace."""
        if self.local_path and os.path.exists(self.local_path):
            self.data = pd.read_json(self.local_path, lines=True)
        else:
            # Download from HuggingFace
            url = f"{self.HUGGINGFACE_BASE_URL}/{self.split}.jsonl"

            # Check if cached
            if self.cache_dir:
                os.makedirs(self.cache_dir, exist_ok=True)
                cache_path = os.path.join(self.cache_dir, f"{self.split}.jsonl")

                if os.path.exists(cache_path):
                    self.data = pd.read_json(cache_path, lines=True)
                else:
                    self.data = pd.read_json(url, lines=True)
                    self.data.to_json(cache_path, orient='records', lines=True)
            else:
                self.data = pd.read_json(url, lines=True)

        # Build lookup dictionary
        for _, row in self.data.iterrows():
            qid = str(row['query_id'])
            self.qid_to_pseudodoc[qid] = row['pseudo_doc']

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> Dict:
        """
        Returns:
            dict with keys: query_id, query, pseudo_doc
        """
        row = self.data.iloc[idx]
        return {
            'query_id': str(row['query_id']),
            'query': row['query'],
            'pseudo_doc': row['pseudo_doc']
        }

    def get_by_id(self, qid: str) -> Optional[str]:
        """Get pseudo-document by query ID."""
        return self.qid_to_pseudodoc.get(str(qid))

    def get_all_query_ids(self) -> List[str]:
        """Get all query IDs with pseudo-documents."""
        return list(self.qid_to_pseudodoc.keys())

    def to_dict(self) -> Dict[str, str]:
        """Return mapping of query_id -> pseudo_doc."""
        return self.qid_to_pseudodoc.copy()


def load_pseudo_documents(
    split: str = 'dev',
    cache_dir: Optional[str] = None
) -> PseudoDocDataset:
    """
    Load pseudo-documents from intfloat/query2doc_msmarco.

    Args:
        split: 'train', 'dev', 'test', 'trec_dl2019', 'trec_dl2020'
        cache_dir: Directory to cache downloaded files

    Returns:
        PseudoDocDataset instance

    Example:
        >>> pseudo_docs = load_pseudo_documents('dev')
        >>> print(pseudo_docs[0])
        {'query_id': '1048585', 'query': "what is paula deen's brother",
         'pseudo_doc': "Paula Deen's brother is named Earl W. ..."}
    """
    return PseudoDocDataset(split=split, cache_dir=cache_dir)


def expand_query_sparse(query: str, pseudo_doc: str, n: int = 5) -> str:
    """
    Expand query for sparse retrieval (BM25) as per paper.

    Formula: q+ = concat({q} × n, d')

    Args:
        query: Original query
        pseudo_doc: Generated pseudo-document
        n: Number of times to repeat query (default: 5 as per paper)

    Returns:
        Expanded query string
    """
    repeated_query = ' '.join([query] * n)
    return f"{repeated_query} {pseudo_doc}"


def expand_query_dense(query: str, pseudo_doc: str, sep: str = "[SEP]") -> str:
    """
    Expand query for dense retrieval as per paper.

    Formula: q+ = concat(q, [SEP], d')

    Args:
        query: Original query
        pseudo_doc: Generated pseudo-document
        sep: Separator token (default: [SEP])

    Returns:
        Expanded query string
    """
    return f"{query} {sep} {pseudo_doc}"


class MSMarcoQADataset(Dataset):
    """
    Dataset for MS-MARCO QA with answers from HuggingFace.

    Source: https://huggingface.co/datasets/microsoft/ms_marco

    Columns: query_id, query, query_type, answers, wellFormedAnswers, passages
    """

    VALID_SPLITS = ['train', 'validation', 'test']
    VALID_VERSIONS = ['v1.1', 'v2.1']

    def __init__(
        self,
        split: str = 'validation',
        version: str = 'v1.1',
        cache_dir: Optional[str] = None
    ):
        """
        Args:
            split: 'train', 'validation', 'test'
            version: 'v1.1' (102k rows) or 'v2.1' (1.01M rows)
            cache_dir: Directory to cache downloaded files
        """
        if split not in self.VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}'. Must be one of {self.VALID_SPLITS}")
        if version not in self.VALID_VERSIONS:
            raise ValueError(f"Invalid version '{version}'. Must be one of {self.VALID_VERSIONS}")

        self.split = split
        self.version = version
        self.cache_dir = cache_dir
        self.data = None
        self.qid_to_answers: Dict[str, List[str]] = {}
        self.qid_to_passages: Dict[str, Dict] = {}

        self._load()

    def _load(self):
        """Load MS-MARCO QA dataset from HuggingFace."""
        try:
            from datasets import load_dataset

            self.data = load_dataset(
                "microsoft/ms_marco",
                name=self.version,
                split=self.split,
                cache_dir=self.cache_dir
            )

            # Build lookup dictionaries
            for item in self.data:
                qid = str(item['query_id'])
                self.qid_to_answers[qid] = item.get('answers', [])
                self.qid_to_passages[qid] = item.get('passages', {})

        except ImportError:
            raise ImportError("Please install 'datasets' package: pip install datasets")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> Dict:
        """
        Returns:
            dict with keys: query_id, query, query_type, answers,
                           wellFormedAnswers, passages
        """
        item = self.data[idx]
        return {
            'query_id': str(item['query_id']),
            'query': item['query'],
            'query_type': item.get('query_type', ''),
            'answers': item.get('answers', []),
            'wellFormedAnswers': item.get('wellFormedAnswers', []),
            'passages': item.get('passages', {})
        }

    def get_answers_by_id(self, qid: str) -> List[str]:
        """Get answers for a query ID."""
        return self.qid_to_answers.get(str(qid), [])

    def get_passages_by_id(self, qid: str) -> Dict:
        """Get passages for a query ID."""
        return self.qid_to_passages.get(str(qid), {})

    def get_all_query_ids(self) -> List[str]:
        """Get all query IDs."""
        return list(self.qid_to_answers.keys())


def load_msmarco_qa(
    split: str = 'validation',
    version: str = 'v1.1',
    cache_dir: Optional[str] = None
) -> MSMarcoQADataset:
    """
    Load MS-MARCO QA dataset with answers from HuggingFace.

    Args:
        split: 'train', 'validation', 'test'
        version: 'v1.1' (102k rows) or 'v2.1' (1.01M rows)
        cache_dir: Directory to cache downloaded files

    Returns:
        MSMarcoQADataset instance

    Example:
        >>> qa_data = load_msmarco_qa('validation', 'v1.1')
        >>> print(qa_data[0])
        {'query_id': '...', 'query': '...', 'answers': [...], ...}

        >>> # Get answers by query ID
        >>> answers = qa_data.get_answers_by_id('1048585')
    """
    return MSMarcoQADataset(split=split, version=version, cache_dir=cache_dir)


# =============================================================================
# TREC Deep Learning Track 2019/2020 DataLoaders
# =============================================================================

class TRECQrelsDataset(Dataset):
    """
    Dataset for TREC DL relevance judgments.

    Format: query_id Q0 passage_id relevance (space-separated)

    Relevance levels for TREC DL:
    - 0: Not relevant
    - 1: Related
    - 2: Highly relevant
    - 3: Perfectly relevant
    """

    def __init__(self, file_path: str):
        """
        Args:
            file_path: Path to TREC qrels file (e.g., 2019qrels-pass.txt)
        """
        self.file_path = file_path
        self.qrels: List[Tuple[str, str, int]] = []  # (qid, pid, relevance)
        self.qid_to_pids: Dict[str, List[Tuple[str, int]]] = {}  # qid -> [(pid, rel), ...]
        self.qid_to_relevant: Dict[str, List[str]] = {}  # qid -> [relevant pids]

        self._load()

    def _load(self):
        """Load TREC format qrels."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # TREC format: query_id Q0 passage_id relevance
                    parts = line.split()
                    if len(parts) >= 4:
                        qid = parts[0]
                        pid = parts[2]
                        rel = int(parts[3])

                        self.qrels.append((qid, pid, rel))

                        # Store all judgments
                        if qid not in self.qid_to_pids:
                            self.qid_to_pids[qid] = []
                        self.qid_to_pids[qid].append((pid, rel))

                        # Store only relevant passages (rel > 0)
                        if rel > 0:
                            if qid not in self.qid_to_relevant:
                                self.qid_to_relevant[qid] = []
                            self.qid_to_relevant[qid].append(pid)

    def __len__(self) -> int:
        return len(self.qrels)

    def __getitem__(self, idx) -> Tuple[str, str, int]:
        return self.qrels[idx]

    def get_relevant_passages(self, qid: str, min_relevance: int = 1) -> List[str]:
        """Get relevant passage IDs for a query with minimum relevance."""
        if qid not in self.qid_to_pids:
            return []
        return [pid for pid, rel in self.qid_to_pids[qid] if rel >= min_relevance]

    def get_all_judgments(self, qid: str) -> List[Tuple[str, int]]:
        """Get all (passage_id, relevance) pairs for a query."""
        return self.qid_to_pids.get(qid, [])

    def get_all_query_ids(self) -> List[str]:
        """Get all unique query IDs."""
        return list(self.qid_to_pids.keys())

    def to_dict(self) -> Dict[str, Dict[str, int]]:
        """Convert to nested dict format: {qid: {pid: rel}}."""
        result = {}
        for qid, judgments in self.qid_to_pids.items():
            result[qid] = {pid: rel for pid, rel in judgments}
        return result


class TRECTop1000Dataset(Dataset):
    """
    Dataset for TREC DL top-1000 candidate passages.

    Format: query_id <TAB> passage_id <TAB> query_text <TAB> passage_text

    This contains the candidate passages to re-rank for evaluation.
    """

    def __init__(self, file_path: str):
        """
        Args:
            file_path: Path to top1000 TSV file
                      (e.g., msmarco-passagetest2019-top1000.tsv)
        """
        self.file_path = file_path
        self.data: List[Dict] = []
        self.qid_to_candidates: Dict[str, List[Dict]] = {}
        self.pid_to_text: Dict[str, str] = {}

        self._load()

    def _load(self):
        """Load top1000 candidates."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 4:
                        qid = parts[0]
                        pid = parts[1]
                        query = parts[2]
                        passage = parts[3]

                        item = {
                            'qid': qid,
                            'pid': pid,
                            'query': query,
                            'passage': passage
                        }
                        self.data.append(item)

                        # Group by query
                        if qid not in self.qid_to_candidates:
                            self.qid_to_candidates[qid] = []
                        self.qid_to_candidates[qid].append(item)

                        # Store passage text
                        self.pid_to_text[pid] = passage

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> Dict:
        return self.data[idx]

    def get_candidates_for_query(self, qid: str) -> List[Dict]:
        """Get all candidate passages for a query."""
        return self.qid_to_candidates.get(qid, [])

    def get_passage_text(self, pid: str) -> Optional[str]:
        """Get passage text by passage ID."""
        return self.pid_to_text.get(pid)

    def get_all_query_ids(self) -> List[str]:
        """Get all unique query IDs."""
        return list(self.qid_to_candidates.keys())

    def get_query_text(self, qid: str) -> Optional[str]:
        """Get query text by query ID."""
        candidates = self.qid_to_candidates.get(qid, [])
        if candidates:
            return candidates[0]['query']
        return None


class TRECDLDataset(Dataset):
    """
    Dataset for TREC Deep Learning Track evaluation.

    Combines:
    - Queries (msmarco-test20XX-queries.tsv)
    - Qrels (20XXqrels-pass.txt)
    - Top-1000 candidates (msmarco-passagetest20XX-top1000.tsv)
    - Optional: Pseudo-documents from Query2doc

    Suitable for re-ranking evaluation on TREC DL 2019/2020.
    """

    def __init__(
        self,
        queries_path: str,
        qrels_path: str,
        top1000_path: str,
        pseudo_docs: Optional[PseudoDocDataset] = None
    ):
        """
        Args:
            queries_path: Path to queries TSV file
            qrels_path: Path to TREC qrels file
            top1000_path: Path to top1000 candidates TSV file
            pseudo_docs: Optional PseudoDocDataset for query expansion
        """
        self.queries = QueryDataset(queries_path)
        self.qrels = TRECQrelsDataset(qrels_path)
        self.top1000 = TRECTop1000Dataset(top1000_path)
        self.pseudo_docs = pseudo_docs

        # Get queries that have both qrels and candidates
        qrels_qids = set(self.qrels.get_all_query_ids())
        top1000_qids = set(self.top1000.get_all_query_ids())
        self.query_ids = list(qrels_qids.intersection(top1000_qids))

        print(f"Loaded {len(self.query_ids)} queries with both qrels and candidates")

    def __len__(self) -> int:
        return len(self.query_ids)

    def __getitem__(self, idx) -> Dict:
        """
        Returns:
            dict with keys: qid, query, candidates, qrels, pseudo_doc (optional)
        """
        qid = self.query_ids[idx]
        query = self.queries.get_by_id(qid) or self.top1000.get_query_text(qid)

        # Get candidate passages
        candidates = self.top1000.get_candidates_for_query(qid)

        # Get relevance judgments
        qrels = self.qrels.get_all_judgments(qid)
        qrels_dict = {pid: rel for pid, rel in qrels}

        result = {
            'qid': qid,
            'query': query,
            'candidates': candidates,
            'qrels': qrels_dict,
            'num_candidates': len(candidates),
            'num_relevant': len([r for r in qrels_dict.values() if r > 0])
        }

        # Add pseudo-doc if available
        if self.pseudo_docs:
            pseudo_doc = self.pseudo_docs.get_by_id(qid)
            result['pseudo_doc'] = pseudo_doc

        return result

    def get_query_with_expansion(
        self,
        qid: str,
        method: str = 'sparse',
        n: int = 5
    ) -> Optional[str]:
        """
        Get expanded query using pseudo-document.

        Args:
            qid: Query ID
            method: 'sparse' for BM25, 'dense' for dense retrieval
            n: Number of query repetitions for sparse (default: 5)

        Returns:
            Expanded query string or None if no pseudo-doc
        """
        if not self.pseudo_docs:
            return None

        query = self.queries.get_by_id(qid) or self.top1000.get_query_text(qid)
        pseudo_doc = self.pseudo_docs.get_by_id(qid)

        if not query or not pseudo_doc:
            return None

        if method == 'sparse':
            return expand_query_sparse(query, pseudo_doc, n=n)
        else:
            return expand_query_dense(query, pseudo_doc)

    def get_reranking_pairs(self, qid: str) -> List[Tuple[str, str, int]]:
        """
        Get (query, passage, relevance) pairs for re-ranking.

        Args:
            qid: Query ID

        Returns:
            List of (query, passage_text, relevance) tuples
        """
        query = self.queries.get_by_id(qid) or self.top1000.get_query_text(qid)
        candidates = self.top1000.get_candidates_for_query(qid)
        qrels = {pid: rel for pid, rel in self.qrels.get_all_judgments(qid)}

        pairs = []
        for cand in candidates:
            rel = qrels.get(cand['pid'], 0)
            pairs.append((query, cand['passage'], rel))

        return pairs

    def get_statistics(self) -> Dict:
        """Get dataset statistics."""
        total_candidates = sum(
            len(self.top1000.get_candidates_for_query(qid))
            for qid in self.query_ids
        )
        total_relevant = sum(
            len(self.qrels.get_relevant_passages(qid))
            for qid in self.query_ids
        )

        return {
            'num_queries': len(self.query_ids),
            'total_candidates': total_candidates,
            'avg_candidates_per_query': total_candidates / len(self.query_ids),
            'total_relevant': total_relevant,
            'avg_relevant_per_query': total_relevant / len(self.query_ids),
            'has_pseudo_docs': self.pseudo_docs is not None
        }


def load_trec_dl(
    data_dir: str,
    year: str = '2019',
    pseudo_docs_cache: Optional[str] = None
) -> TRECDLDataset:
    """
    Load TREC Deep Learning Track dataset.

    Args:
        data_dir: Path to trec_dl_20XX directory
        year: '2019' or '2020'
        pseudo_docs_cache: Optional cache directory for pseudo-documents

    Returns:
        TRECDLDataset instance

    Example:
        >>> # Load TREC DL 2019
        >>> trec19 = load_trec_dl("data/trec_dl_2019", year="2019")
        >>> print(trec19.get_statistics())

        >>> # Load with pseudo-documents for query expansion
        >>> trec19 = load_trec_dl(
        ...     "data/trec_dl_2019",
        ...     year="2019",
        ...     pseudo_docs_cache="data/pseudo_docs"
        ... )
        >>> expanded = trec19.get_query_with_expansion("1108939", method="sparse")
    """
    queries_path = os.path.join(data_dir, f"msmarco-test{year}-queries.tsv")
    qrels_path = os.path.join(data_dir, f"{year}qrels-pass.txt")
    top1000_path = os.path.join(data_dir, f"msmarco-passagetest{year}-top1000.tsv")

    # Load pseudo-documents if cache dir provided
    pseudo_docs = None
    if pseudo_docs_cache:
        split = f"trec_dl{year}"
        try:
            pseudo_docs = load_pseudo_documents(split, cache_dir=pseudo_docs_cache)
        except Exception as e:
            print(f"Warning: Could not load pseudo-documents for {split}: {e}")

    return TRECDLDataset(
        queries_path=queries_path,
        qrels_path=qrels_path,
        top1000_path=top1000_path,
        pseudo_docs=pseudo_docs
    )


if __name__ == "__main__":
    # Example usage
    DATA_DIR = "data/raw"

    # Test QueryDataset
    print("Testing QueryDataset...")
    queries = QueryDataset(os.path.join(DATA_DIR, "queries", "queries.dev.tsv"))
    print(f"Total queries: {len(queries)}")
    print(f"Sample: {queries[0]}")

    # Test CollectionDataset
    print("\nTesting CollectionDataset...")
    collection = CollectionDataset(os.path.join(DATA_DIR, "collection.tsv"))
    print(f"Total passages: {len(collection)}")

    # Test QrelsDataset
    print("\nTesting QrelsDataset...")
    qrels = QrelsDataset(os.path.join(DATA_DIR, "qrels.dev.tsv"))
    print(f"Total qrels: {len(qrels)}")
    print(f"Sample: {qrels[0]}")

    # Test PseudoDocDataset
    print("\nTesting PseudoDocDataset...")
    pseudo_docs = load_pseudo_documents('dev', cache_dir="data/pseudo_docs")
    print(f"Total pseudo-docs: {len(pseudo_docs)}")
    print(f"Sample: {pseudo_docs[0]}")
