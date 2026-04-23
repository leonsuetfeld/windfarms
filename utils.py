from pathlib import Path

def get_filepaths_in_dir(directory, endswith=None, startswith=None, contains=None, not_endswith=None,
                         not_startswith=None, not_contains=None):

    def check_criteria(file_name, criteria, check_fn, invert=False):
        if criteria is None:
            return True
        if not isinstance(criteria, list):
            criteria = [criteria]
        return invert != any(check_fn(file_name, criterion) for criterion in criteria)

    directory_path = Path(directory)
    all_files = []

    for file_path in directory_path.rglob('*'):
        if file_path.is_file():
            file_name = file_path.name
            if (check_criteria(file_name, endswith, str.endswith) and
                check_criteria(file_name, startswith, str.startswith) and
                check_criteria(file_name, contains, lambda fn, c: c in fn) and
                check_criteria(file_name, not_endswith, str.endswith, True) and
                check_criteria(file_name, not_startswith, str.startswith, True) and
                check_criteria(file_name, not_contains, lambda fn, c: c in fn, True)):
                all_files.append(str(file_path))

    all_files.sort()
    return all_files


def make_sure_dir_exists(dir_path):
    """Checks if the directory for a given path exists and creates it if not.
       Works with both str and Path inputs, and normalizes path separators."""

    path = Path(dir_path)
    if path.suffix:
        dir_to_create = path.parent
    else:
        dir_to_create = path

    if not dir_to_create.exists():
        dir_to_create.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_to_create}")
