import yaml
import os

def load_config(config_path):
    """
    Loads a YAML config and resolves ${base_dir} placeholders.
    """
    with open(config_path, 'r') as f:
        # Load as raw string first to do replacement
        raw_content = f.read()
    
    # Initial load to find the base_dir value
    temp_config = yaml.safe_load(raw_content)
    base_dir = temp_config.get('base_dir', '')

    # Replace all occurrences of ${base_dir} with the actual path
    resolved_content = raw_content.replace('${base_dir}', base_dir)
    
    # Final load of the resolved YAML
    return yaml.safe_load(resolved_content)
