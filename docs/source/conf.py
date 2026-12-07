# Configuration file for the Sphinx documentation builder.
import ast
import dataclasses
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path
from typing import get_overloads
from urllib.parse import quote

import nbformat
import sphinx.util.inspect
from sphinx.ext.autodoc import AttributeDocumenter, ClassDocumenter, MethodDocumenter, PropertyDocumenter
from sphinx.util.inspect import isclassmethod, isstaticmethod, signature, stringify_signature
from sphinx_pyproject import SphinxConfig

from mr2 import __version__ as project_version

sys.path.insert(0, os.path.abspath('../../src'))  # Source code dir relative to this file

config = SphinxConfig('../../pyproject.toml', globalns=globals(), config_overrides={'version': project_version})


project = name
author = author
version = version

extensions = [
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx_github_style',
    'sphinx.ext.napoleon',
    'myst_nb',
    'sphinx.ext.mathjax',
    'sphinx-mathjax-offline',
    'sphinx.ext.intersphinx',
    'sphinx_autodoc_typehints',
    'sphinx.ext.autosectionlabel',
    'sphinx_copybutton',
    'sphinx_last_updated_by_git',
    'sphinx_design',
]


intersphinx_mapping = {
    'torch': ('https://pytorch.org/docs/stable/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'ismrmrd': ('https://ismrmrd.readthedocs.io/en/latest/', None),
    'einops': ('https://einops.rocks/', None),
    'python': ('https://docs.python.org/3', None),
    'pydicom': ('https://pydicom.github.io/pydicom/stable/', None),
    'pypulseq': ('https://pypulseq.readthedocs.io/en/master/', None),
    'torchkbnufft': ('https://torchkbnufft.readthedocs.io/en/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'ptwt': ('https://pytorch-wavelet-toolbox.readthedocs.io/en/latest/', None),
    'typing-extensions': ('https://typing-extensions.readthedocs.io/en/latest/', None),
}

autosectionlabel_prefix_document = True
napoleon_use_param = True
napoleon_use_rtype = False
typehints_defaults = 'comma'
typehints_use_signature = True
typehints_use_signature_return = True
typehints_use_rtype = False
typehints_document_rtype = False
autosummary_generate = True
autosummary_imported_members = False
autosummary_ignore_module_all = False
autodoc_member_order = 'groupwise'
autodoc_preserve_defaults = True
autodoc_class_signature = 'separated'
templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']
source_suffix = {'.rst': 'restructuredtext', '.txt': 'restructuredtext', '.md': 'markdown'}
myst_enable_extensions = [
    'amsmath',
    'dollarmath',
]
nb_execution_mode = 'auto'
nb_output_stderr = 'remove'
nb_output_stdout = 'remove'
nb_execution_timeout = 120
nb_merge_streams=True


def get_build_info() -> dict[str, str | bool]:
    """Describe the branch, pull request or commit the documentation is built from."""
    repo_url = 'https://github.com/fzimmermann89/mr2'
    if os.environ.get('GITHUB_EVENT_NAME') == 'pull_request':
        with Path(os.environ['GITHUB_EVENT_PATH']).open() as file:
            pull_request = json.load(file)['pull_request']
        # CI builds the pull request merged into its base branch; name the head commit, which readers can look up.
        source = f'pull request #{pull_request["number"]} (merged into {pull_request["base"]["ref"]})'
        source_url = pull_request['html_url']
        sha = pull_request['head']['sha']
    elif os.environ.get('GITHUB_ACTIONS'):
        branch = os.environ.get('GITHUB_REF_NAME', '')
        source, source_url = branch, f'{repo_url}/tree/{quote(branch, safe="")}'
        sha = os.environ.get('GITHUB_SHA', '')
    else:

        def git(*args: str) -> str:
            try:
                result = subprocess.run(['git', *args], capture_output=True, text=True, cwd=Path(__file__).parent)
            except OSError:
                return ''
            return result.stdout.strip() if result.returncode == 0 else ''

        source, source_url = f'local branch {git("branch", "--show-current") or "(detached HEAD)"}', ''
        sha = git('rev-parse', 'HEAD')
        if git('status', '--porcelain', '--untracked-files=no'):
            source += ' with uncommitted changes'
    return {
        'source': source,
        'source_url': source_url,
        'is_main': source == 'main',
        'sha': sha[:8],
        'sha_url': f'{repo_url}/commit/{sha}' if sha else '',
    }


build_info = get_build_info()

html_favicon = '_static/favicon.svg'
html_theme = 'furo'
html_title = 'MR²'
html_show_sphinx = False
html_show_copyright = False
html_show_sourcelink = False
html_static_path = ['_static']
html_css_files = ['custom.css']
html_js_files = ['sidebar.js']
html_theme_options = {
    'light_logo': 'logo.svg',
    'dark_logo': 'logo_white.svg',
    'sidebar_hide_name': True,
    'top_of_page_buttons': [],
    'announcement': ''
    if build_info['is_main']
    else (
        f'Preview: {escape(str(build_info["source"]))}'
        + (f', commit {escape(str(build_info["sha"]))}' if build_info['sha'] else '')
        + '. Documentation of the main branch: '
        '<a href="https://fzimmermann89.github.io/mr2/">fzimmermann89.github.io/mr2</a>'
    ),
    'light_css_variables': {
        'font-stack': 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
        'font-stack--monospace': 'ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace',
        'font-stack--headings': 'var(--font-stack)',
        'color-brand-primary': '#1a4f8b',
        'color-brand-content': '#1f5fa8',
        'color-brand-visited': '#1f5fa8',
        'color-link': '#0969da',
        'color-link--hover': '#0969da',
        'color-link--visited': '#0969da',
        'color-link--visited--hover': '#0969da',
        'color-api-name': '#0f3d6e',
        'color-api-pre-name': '#5b6b7d',
        'color-highlight-on-target': '#fff4cc',
        'color-announcement-background': '#1a4f8b',
        'color-announcement-text': '#ffffff',
    },
    'dark_css_variables': {
        'color-brand-primary': '#8fb8ec',
        'color-brand-content': '#8fb8ec',
        'color-brand-visited': '#8fb8ec',
        'color-link': '#4493f8',
        'color-link--hover': '#4493f8',
        'color-link--visited': '#4493f8',
        'color-link--visited--hover': '#4493f8',
        'color-api-name': '#b4d1f5',
        'color-api-pre-name': '#9aa7b6',
        'color-highlight-on-target': '#3d3520',
        'color-announcement-background': '#1a4f8b',
        'color-announcement-text': '#ffffff',
    },
    'footer_icons': [
        {
            'name': 'GitHub',
            'url': 'https://github.com/fzimmermann89/mr2',
            'class': '',
            'html': (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16"><path fill-r'
                'ule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-'
                '.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1'
                '.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31'
                '-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .2'
                '7 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3'
                '.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-'
                '3.58-8-8-8z"></path></svg>'
            ),
        },
    ],
}
html_context = {
    'display_github': False,
    'github_user': 'fzimmermann89',
    'github_repo': 'mr2',
    'github_version': 'main',
    'build_info': build_info,
}
toc_object_entries_show_parents = 'hide'
python_maximum_signature_line_length = 120
linkcode_blob = html_context['github_version']
linkcode_link_text = '[source]'
default_role = 'py:obj'
pygments_style = 'friendly'
pygments_dark_style = 'github-dark'

def get_lambda_source(obj):
    """Convert lambda to source code."""
    source = inspect.getsource(obj)
    for node in ast.walk(ast.parse(source.strip())):
        if isinstance(node, ast.Lambda):
            return ast.unparse(node.body)


class DefaultValue:
    """Used to store default values of dataclass fields with default factory."""

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        """This is called by sphinx when rendering the default value."""
        return self.value


def rewrite_dataclass_init_default_factories(app, obj, bound_method) -> None:
    """Replace default fields in dataclass.__init__."""
    if (
        'init' not in str(obj)
        or not getattr(obj, '__defaults__', None)
        or not any(isinstance(d, dataclasses._HAS_DEFAULT_FACTORY_CLASS) for d in obj.__defaults__)
    ):
        # not an dataclass.__init__ method with default factory
        return
    parameters = inspect.signature(obj).parameters
    module = sys.modules[obj.__module__]
    class_ref = getattr(module, obj.__qualname__.split('.')[0])
    defaults = {}
    for field in dataclasses.fields(class_ref):
        if field.default_factory is not dataclasses.MISSING:
            if field.name not in parameters:
                continue
            if hasattr(field.default_factory, '__name__') and field.default_factory.__name__ == '<lambda>':
                defaults[field.name] = DefaultValue(get_lambda_source(field.default_factory))
            elif hasattr(field.default_factory, '__name__'):
                defaults[field.name] = DefaultValue(field.default_factory.__name__ + '()')
            else:
                continue
    new_defaults = tuple(
        defaults.get(name, param.default) for name, param in parameters.items() if param.default != inspect._empty
    )
    obj.__defaults__ = new_defaults


def autodoc_inherit_overload(app, what, name, obj, options, sig, ret_ann):
    """Create overloaded signatures."""
    if what in ('function', 'method') and callable(obj):
        try:
            overloads = get_overloads(obj)
        except:
            return (sig, ret_ann)
        if overloads:
            kwargs = {}
            if app.config.autodoc_typehints in ('none', 'description'):
                kwargs['show_annotation'] = False
            if app.config.autodoc_typehints_format == 'short':
                kwargs['unqualified_typehints'] = True
            type_aliases = app.config.autodoc_type_aliases
            bound_method = what == 'method'
            sigs = []
            for overload in overloads:
                if hasattr(overload, '__func__'):
                    overload = overload.__func__  # classmethod or staticmethod
                overload_sig = signature(overload, bound_method=bound_method, type_aliases=type_aliases)
                sigs.append(stringify_signature(overload_sig, **kwargs))
            return '\n'.join(sigs), None


class CustomClassDocumenter(ClassDocumenter):
    """Custom Documenter to reorder class members."""

    def sort_members(self, documenters: list[tuple['Documenter', bool]], order: str) -> list[tuple['Documenter', bool]]:
        """Sort the given member list with custom logic for `groupwise` ordering."""
        if order == 'groupwise':
            if not self.parse_name() or not self.import_object():
                return documenters
            # Split members into groups (non-inherited,inherited)
            static_methods = [], []
            class_methods = [], []
            special_methods = [], []
            instance_methods = [], []
            attributes = [], []
            properties = [], []
            other = [], []
            others_methods = []
            init_method = []
            call_methods = []

            for documenter in documenters:
                doc = documenter[0]
                parsed = doc.parse_name() and doc.import_object()
                inherited = parsed and doc.object_name not in self.object.__dict__
                if isinstance(doc, AttributeDocumenter):
                    attributes[inherited].append(documenter)
                elif isinstance(doc, PropertyDocumenter):
                    properties[inherited].append(documenter)
                elif isinstance(doc, MethodDocumenter):
                    if not parsed:
                        others_methods.append(documenter)
                        continue
                    if doc.object_name == '__init__':
                        init_method.append(documenter)
                    elif doc.object_name in ('__call__', 'forward', 'adjoint'):
                        call_methods.append(documenter)
                    elif doc.object_name[:2] == '__':
                        special_methods[inherited].append(documenter)
                    elif isclassmethod(doc.object):
                        class_methods[inherited].append(documenter)
                    elif isstaticmethod(doc.object):
                        static_methods[inherited].append(documenter)
                    else:
                        instance_methods[inherited].append(documenter)
                else:
                    other[inherited].append(documenter)
                    continue
            # Combine groups in the desired order
            constructors = init_method + class_methods[0] + class_methods[1]
            call_methods = sorted(call_methods, key=lambda x: x[0].object_name)
            methods = (
                call_methods
                + instance_methods[0]
                + instance_methods[1]
                + others_methods
                + static_methods[0]
                + static_methods[1]
                + special_methods[0]
                + special_methods[1]
            )
            return (
                constructors
                + attributes[0]
                + attributes[1]
                + properties[0]
                + properties[1]
                + methods
                + other[0]
                + other[1]
            )
        else:
            return super().sort_members(documenters, order)


def replace_patterns_in_markdown(app, docname, source):
    """Replace patterns like `module.class` with {py:obj}`module.class` in Markdown cells."""
    if '_notebooks' not in docname:
        return
    notebook = nbformat.reads(source[0], as_version=4)
    for cell in notebook.cells:
        if cell['cell_type'] == 'markdown':
            # Replace with `text` with {py:obj}`text`. leave ``text`` as is.
            cell['source'] = re.sub(r'(?<!`)`([^`]+)`(?!`)', r'{py:obj}`\1`', cell['source'])

    source[0] = nbformat.writes(notebook)


def sync_notebooks(source_folder, dest_folder):
    """Sync notebooks from source to destination folder.

    Copy only new or updated files.
    Set execution mode to 'force' for all copied files and 'off' for all existing files.
    """
    dest = Path(dest_folder)
    dest.mkdir(parents=True, exist_ok=True)
    for src_file in Path(source_folder).iterdir():
        if src_file.is_file():
            dest_file = dest / src_file.name
            if not dest_file.exists() or src_file.stat().st_mtime > dest_file.stat().st_mtime:
                shutil.copy2(src_file, dest_file)
                print(f'Copied {src_file} to {dest_file}. ', end='')
                if os.environ.get('NORUN') == '1':
                    print('NORUN: Skipping execution.')
                    mode = 'off'
                else:
                    print('Setting execution mode to "force".')
                    mode = 'force'
            else:
                print(f'Existing {dest_file}. Skipping execution.')
                mode = 'off'
            content = nbformat.read(dest_file, as_version=nbformat.NO_CONVERT)
            content.metadata['mystnb'] = {'execution_mode': mode}
            nbformat.write(content, dest_file)

object_description_original = sphinx.util.inspect.object_description
def object_description_function_repr_overwrite(obj, *, _seen: frozenset[int] = frozenset()) -> str:
    """Overwrite sphinx default function representation to use functionname instead of <functionname>.

    <> would break interspinx and formatting of the function name."""
    if callable(obj):
        return obj.__name__ + '()'
    return object_description_original(obj, _seen=_seen)


def setup(app):
    app.set_html_assets_policy('always')  # forces mathjax on all pages
    app.connect('autodoc-before-process-signature', rewrite_dataclass_init_default_factories)
    app.connect('autodoc-process-signature', autodoc_inherit_overload, 0)
    app.connect('source-read', replace_patterns_in_markdown)
    app.add_autodocumenter(CustomClassDocumenter, True)
    sphinx.util.inspect.object_description = object_description_function_repr_overwrite

    sync_notebooks(app.srcdir.parent.parent / 'examples' / 'notebooks', app.srcdir / '_notebooks')
