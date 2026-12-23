import React, { useEffect } from 'react';
import { useParams } from 'react-router-dom';
import { NetworkWorkspace } from '../components/graph/NetworkWorkspace';
import { useWorkspaceStore } from '../stores/workspace-store';

export const NetworkGraphPage: React.FC = () => {
  const { id } = useParams<{ id?: string }>();
  const { activeAccountId, setActiveAccountId } = useWorkspaceStore();
  const seedId = id || activeAccountId || 'ACCT_097111';

  useEffect(() => {
    if (id && id !== activeAccountId) {
      setActiveAccountId(id);
    }
  }, [id, activeAccountId, setActiveAccountId]);

  return <NetworkWorkspace seedAccountId={seedId} />;
};
