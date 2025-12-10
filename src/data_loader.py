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
