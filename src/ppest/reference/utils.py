"""General utility functions for reference data processing.

This module provides shared helper functions for string formatting and
exporting pandas DataFrames to standardised CSV files with headers.
"""

# Standard library imports.
import pathlib
import textwrap

# Third party imports.
import pandas as pd


def _format_paragraph(
    text: str,
    dedent: bool = True,
    width: int = 78,
    initial_indent: str = "# ",
    subsequent_indent: str = "# ",
    break_long_words: bool = False,
    break_on_hyphens: bool = False,
) -> str:
    """Formats a multi-line string into a wrapped, indented paragraph.

    This utility function applies `textwrap.dedent` to remove common leading
    whitespace from a multi-line string, and then `textwrap.fill` to wrap the
    text to a specified width with comment-style indentation.

    Args:
        text: The string content to format.
        dedent: Whether to apply `textwrap.dedent` before filling.
        width: The maximum width of each line after wrapping.
        initial_indent: The string to prepend to the first line.
        subsequent_indent: The string to prepend to all lines after the first.
        break_long_words: Whether long words may be broken.
        break_on_hyphens: Whether to break lines on hyphens.

    Returns:
        The formatted string, wrapped to the specified width and indented.
    """

    if dedent:
        text = textwrap.dedent(text)

    return textwrap.fill(
        text,
        width=width,
        initial_indent=initial_indent,
        subsequent_indent=subsequent_indent,
        break_long_words=break_long_words,
        break_on_hyphens=break_on_hyphens,
    )


def export_dataframe(
    target: str | pathlib.Path,
    header: str,
    dataframe: pd.DataFrame,
) -> None:
    """Exports a `pd.DataFrame` to a CSV file with a comment block header.

    This function first writes a descriptive header string to the target file
    and then appends the DataFrame content in CSV format.

    Args:
        target: The file path where the CSV will be saved.
        header: The formatted comment block to use as the file header.
        dataframe: The `pd.DataFrame` to export.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    if not isinstance(header, str):
        raise TypeError("The input `header` must be a string.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    with open(target, "w") as f:
        f.write(header)

    dataframe.to_csv(
        target,
        mode="a",
        header=True,
        index=False,
    )
