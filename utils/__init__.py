# Make utils a regular package to avoid conflicts with external 'utils' package.
# This ensures imports like `from utils.text_utils import load_documents` resolve
# to the local project package.
