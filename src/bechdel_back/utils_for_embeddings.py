"""Helpers for parsing token lists and generating Word2Vec embeddings."""

import pandas as pd
import numpy as np
import ast
from gensim.models import Word2Vec
from bechdel_back.utils import clean_punctuation, remove_digits


def __parse_string_list(value, cleanup=True):
    """Convert a serialized or parsed list value to a list of strings.

    Missing values and values that do not resolve to a list produce an empty
    list. Non-string items within a list are discarded.

    Args:
        value: A serialized Python list, a list, or a missing value.

    Returns:
        The string items from the value, or an empty list.
    """
    if pd.isna(value):
        return []
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    data = [genre for genre in parsed if isinstance(genre, str)] if isinstance(parsed, list) else []
    if cleanup:
        data = [clean_punctuation(remove_digits(d.casefold())) for d in data]
    return data


def __film_embedding(datalist, model):
    """Calculate an embedding by averaging known token vectors.

    Tokens not present in the model vocabulary are ignored. If no vectors
    are available, a zero vector is returned. A non-list input is reported
    with a warning and returns ``None``.

    Args:
        datalist: List of tokens to embed.
        model: Word2Vec model providing token vectors.

    Returns:
        The mean token vector, a zero vector, or ``None`` for invalid input.
    """
    if isinstance(datalist, list):
        vectors = [model.wv[data] for data in datalist if data in model.wv]
        if vectors:
            return np.nanmean(vectors, axis=0)
        else:
            return np.zeros(model.vector_size)
    else:
        print(f"WARNING ! datalist should be a list, current type is : {type(datalist)}")
        return None


def create_embeddings_from_corpus(dataset: pd.DataFrame, column: str, vector_size=8, window=10):
    """Train a Word2Vec model and return an embedding for each dataset row.

    The selected column is parsed into lists of strings. Non-empty lists form
    the training corpus; a skip-gram model is trained for 50 epochs, then each
    row is represented by the mean vector of its in-vocabulary tokens.

    Args:
        dataset: DataFrame containing the values to embed.
        column: Name of the column containing token lists or their string
            representations.
        vector_size: Number of dimensions in each word vector (default 8).
        window: Maximum context window used during training (default 10).

    Returns:
        A list of NumPy vectors, in dataset row order. Rows with no known
        tokens receive a zero vector.
    """
    corpus = dataset[column].map(__parse_string_list).tolist()
    training_corpus = [data for data in corpus if data]

    model = Word2Vec(
        vector_size=vector_size,
        window=window,
        min_count=1,
        sg=1,
        negative=5,
    )

    model.build_vocab(training_corpus)
    model.train(
        training_corpus,
        total_examples=model.corpus_count,
        epochs=50,
    )

    return [__film_embedding(g, model) for g in corpus]


def output_statistics_for_word2vec_model(dataset: pd.DataFrame, column: str, model: Word2Vec):
    """Print corpus and model statistics for a Word2Vec model.

    Corpus counts are computed from list values in the selected column.
    Vocabulary, vector dimensions, and training metadata are read from the
    supplied model.

    Args:
        dataset: DataFrame containing the corpus values.
        column: Name of the column containing token lists or their string
            representations.
        model: Word2Vec model whose statistics are reported.

    Returns:
        None. The statistics are printed to standard output.
    """
    # Parse the genre lists and calculate corpus statistics
    genre_sentences = []
    for value in dataset[column].dropna():
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
        if isinstance(parsed, list):
            genre_sentences.append([word for word in parsed if isinstance(word, str)])

    corpus_word_count = sum(len(sentence) for sentence in genre_sentences)
    corpus_vocabulary = {word for sentence in genre_sentences for word in sentence}

    print(f"Corpus documents: {len(genre_sentences)}")
    print(f"Words in corpus (total occurrences): {corpus_word_count}")
    print(f"Unique words in corpus: {len(corpus_vocabulary)}")
    print(f"Model vocabulary size: {len(model.wv)}")
    print(f"Vector size: {model.wv.vector_size}")
    print(f"Model corpus count: {getattr(model, 'corpus_count', 'unavailable')}")
    print(f"Model corpus total words: {getattr(model, 'corpus_total_words', 'unavailable')}")
    print(f"Training epochs: {getattr(model, 'epochs', 'unavailable')}")
